"""Fit, freeze and evaluate a selected UnPair rotation on one shared QKV input."""
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from HiFloat4.hif4gptq.gptq.gptq_utils import GPTQ
from ..fixed_rotations import apply_mixh
from ..qwen3_mxfp4.fht32 import apply_fht32
from ..reasoning_trace_calibration.artifacts import sha256
from .joint_rotation import activation, rotation_matrix
from .unpair import GroupScales, accumulate_cross, blocks, fuse, solve_delta


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.monotonic()


def _continuous(weight, target, basis, signs, matrices, delta):
    if target == "hif4":
        return fuse(weight, matrices)
    # Follow mixh_fit: only the paired term uses the signed input columns.
    if basis == "fixed":
        paired = apply_mixh(weight)
    else:
        signed = weight.unflatten(1, (-1, 32)) * signs
        paired = apply_fht32(signed.reshape_as(weight))
    return paired.add_(fuse(weight, delta))


def _quantize(weight, curvature, target, g):
    # GPTQ replaces layer.weight and modifies H. Preserve both for the next branch.
    layer = SimpleNamespace(weight=weight.detach())
    block = GPTQ(layer)
    block.H, block.nsamples = curvature.H.clone(), curvature.nsamples
    block.quantizer = GroupScales(target)
    block.fasterquant(blocksize=128, groupsize=g, percdamp=.01)
    q = layer.weight.bfloat16()
    scales = torch.cat(block.quantizer.scales, dim=1)
    hi = target == "hif4"
    exact = (torch.equal(scales, scales.bfloat16().float()) if hi else
             torch.equal(scales.log2(), scales.log2().round()))
    if (not torch.equal(q.float(), layer.weight) or not torch.isfinite(q).all()
            or scales.shape != (len(q), q.shape[1] // (4 if hi else 32))
            or not torch.isfinite(scales).all() or not (scales > 0).all() or not exact):
        raise ValueError(f"Invalid {target} frozen GPTQ weights or scales")
    return q, scales


def _reload(path, metadata, expected):
    device = expected["signs"].device
    with safe_open(path, framework="pt", device=str(device)) as archive:
        if archive.metadata() != metadata or set(archive.keys()) != expected.keys():
            raise ValueError(f"Changed rotation or QKV mapping on reload: {path}")
        saved = {k: archive.get_tensor(k) for k in expected}
    for k, value in saved.items():
        if value.dtype != expected[k].dtype or not torch.equal(value, expected[k]):
            raise ValueError(f"Changed {k} on reload: {path}")
    return saved


def _measure(validation, target, basis, signs, matrices, weights, continuous, rounded):
    # Preserve the C2 fused GEMM and split its errors before summing across texts.
    sizes = list(map(len, weights))
    w, wc, wq = map(torch.cat, (weights, continuous, rounded))

    def norm2(x):
        return x.square().sum(dtype=torch.float64)

    def energy(y):
        return torch.stack([norm2(z) for z in y.split(sizes, -1)])

    rows, activations = [], []
    for x, s in validation:
        a = activation(x, target, basis, signs)
        reconstructed = blocks(a.float(), len(signs)) @ matrices
        activations.append(torch.stack([norm2(reconstructed - blocks(s.float(), len(signs))), norm2(s.float())]))
        y = F.linear(s.float(), w.float())
        y_bf16 = F.linear(s, w).float()
        rows.append(torch.stack([
            energy(F.linear(a, wq).float() - y_bf16), energy(y_bf16),
            energy(F.linear(a.float(), wc) - y), energy(F.linear(a.float(), wq.float()) - y), energy(y)
        ]))
    rows = torch.stack(rows)
    activations = torch.stack(activations)
    if not torch.isfinite(rows).all() or not torch.isfinite(activations).all():
        raise ValueError("Nonfinite validation errors or reference energy")
    sse, reference, continuous_sse, gptq_sse, fp32_energy = rows.unbind(1)
    act_sse, act_energy = activations.unbind(1)
    if (reference <= 0).any() or (fp32_energy <= 0).any() or (act_energy <= 0).any():
        raise ValueError("Zero validation reference energy")

    def nmse(error, scale):
        return (100 * error.sum() / scale.sum()).item()

    return dict(sse=sse.tolist(), energy=reference.tolist(), continuous_sse=continuous_sse.tolist(),
                gptq_sse=gptq_sse.tolist(), fp32_energy=fp32_energy.tolist(),
                activation_sse=act_sse.tolist(), activation_energy=act_energy.tolist(),
                nmse_percent=dict(activation=nmse(act_sse, act_energy), continuous=nmse(continuous_sse, fp32_energy),
                                  gptq=nmse(gptq_sse, fp32_energy), gptq_bf16=nmse(sse, reference)))


@torch.inference_mode()
def fit_selected(train, validation, weights, target, basis, signs, eta, path, names):
    """Only train contributes to the block solve and full GPTQ curvature."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if not train or not validation or len(weights) != 3 or len(names) != 3:
        raise ValueError("Expected a nonempty QKV calibration and validation split")
    prefix = names[0].rpartition(".")[0]
    if not prefix or list(names) != [prefix + "." + key + "_proj" for key in "qkv"]:
        raise ValueError("Expected ordered, fully qualified QKV names from one group")
    device = signs.device
    start = _clock(device)
    r = rotation_matrix(target, basis, signs)
    g, width = len(r), weights[0].shape[1]
    if not width or width % g or any(w.ndim != 2 or not len(w) or w.shape[1] != width
                                    or w.device != device or w.dtype != torch.bfloat16 for w in weights):
        raise ValueError(f"Incompatible QKV weights at {prefix}")
    for sequences in (train, validation):
        for x, s in sequences:
            if (x.ndim != 2 or not len(x) or x.shape[1] != width or s.shape != x.shape
                    or x.device != device or s.device != device or x.dtype != torch.bfloat16 or s.dtype != x.dtype):
                raise ValueError(f"Invalid shared QKV input at {prefix}")

    gram = r.new_zeros(width // g, g, g)
    cross = torch.zeros_like(gram)
    curvature = GPTQ(SimpleNamespace(weight=weights[0]))
    for x, s in train:
        operand = activation(x, target, basis, signs)
        a = operand.float()
        curvature.add_batch(a, None)
        ab = blocks(a, g)
        gram.baddbmm_(ab.mT, ab)
        accumulate_cross(cross, a, s, r)
    trace = curvature.H.diagonal().sum().item()
    if curvature.nsamples != len(train) or not torch.isfinite(curvature.H).all() or not trace > 0:
        raise ValueError(f"Invalid GPTQ statistics at {prefix}")
    delta = solve_delta(gram, cross, eta)
    matrices = r.T + delta
    continuous = [_continuous(w, target, basis, signs, matrices, delta) for w in weights]
    fitted = _clock(device)
    tensors = {"signs": signs.contiguous(), "rotation": r.contiguous(), "unpair_matrix": matrices.contiguous()}
    for name, w in zip(names, continuous, strict=True):
        q, scales = _quantize(w, curvature, target, g)
        tensors[name + ".weight"] = q.contiguous()
        tensors[name + ".scale"] = scales.contiguous()
    quantized = _clock(device)

    metadata = dict(target=target, basis=basis, version="1", group_size=str(g),
                    eta=str(eta), projections=json.dumps(list(names)), storage="bf16_dequantized_operands")
    save_file(tensors, path, metadata=metadata)
    saved = _reload(path, metadata, tensors)
    if not torch.equal(activation(train[-1][0], target, basis, saved["signs"]), operand):
        raise ValueError(f"Selected activation changed on reload at {prefix}")
    artifact_sha256 = sha256(path)
    reloaded = _clock(device)
    metrics = _measure(validation, target, basis, saved["signs"], saved["unpair_matrix"], weights,
                       continuous, [saved[n + ".weight"] for n in names])
    measured = _clock(device)
    return dict(**metrics, delta_norm=delta.norm().item(), hessian_trace=trace, artifact_sha256=artifact_sha256,
                fit_seconds=fitted - start, gptq_seconds=quantized - fitted,
                reload_seconds=reloaded - quantized, measure_seconds=measured - reloaded)
