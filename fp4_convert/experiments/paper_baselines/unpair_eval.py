"""ACL C2. Compare source-referenced transforms on Q30 layer-0 Q/K/V."""
import argparse
from pathlib import Path
import time

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import _rms_norm, qdq_native_nvfp4
from ..qwen3_mxfp4.format import nvfp4_to_bf16
from ..reasoning_trace_calibration.artifacts import read_json, sha256, write_json
from ..reasoning_trace_calibration.training import samples_for
from .checkpoint import Checkpoint
from .unpair import UnPair, blocks, fuse, solve_delta


PROJECTIONS = ("q_proj", "k_proj", "v_proj")
METRICS = ("continuous", "gptq", "gptq_bf16")


def inputs(root):
    info = read_json(root / "calibration/s1k_clean/manifest.json")
    audit = read_json(root / "isolation/audit.json")
    if audit["status"] != "passed" or audit["s1k_test_overlap"] or audit["s1k_cross_split_overlap"]:
        raise ValueError("S1K isolation failed")
    train, val, hashes = samples_for(root, "matrix_norm_s1k")
    for split, samples in (("train", train), ("val", val)):
        if ([s.source_index for s in samples] != info["selected_indices"][split]
                or any(not s.loss_mask.bool().all() for s in samples)):
            raise ValueError(f"Expected complete audited {split} sequences")
    return train, val, {"root": str(root), "source": info["source"], "seed": info["seed"],
                        "ids": info["selected_indices"], "sha256": hashes,
                        "tokens": [sum(len(s.input_ids) for s in split) for split in (train, val)]}


def qkv(checkpoint, device):
    """Use the fused QKV global scales of the native ModelOpt projection."""
    names = ["model.layers.0.self_attn." + p for p in PROJECTIONS]
    if checkpoint.config["model_type"] != "qwen3_moe" or not set(names) <= checkpoint.native:
        raise ValueError("Expected Q30 with native NVFP4 Q, K and V")
    def shared(suffix):
        return torch.stack([checkpoint.tensor(n + suffix).reshape(()) for n in names]).max().to(device)
    scale = shared(".weight_scale_2")
    weights = [nvfp4_to_bf16(checkpoint.tensor(n + ".weight").to(device),
                             checkpoint.tensor(n + ".weight_scale").to(device), scale) for n in names]
    return torch.cat(weights), [len(w) for w in weights], 1.0 / shared(".input_scale")


def fit(stats, calibration, weight, eta):
    # The full cross term and two alternative targets are for the C2 controls only.
    r = stats.r
    full = torch.zeros_like(stats.gram)
    raw = torch.zeros_like(stats.cross)
    ps, pp = stats.gram.new_zeros(2, len(stats.gram))
    for x, s in calibration:
        a = stats.activation(x)
        stats.add(a, s)
        a = a.float()
        p = (a.reshape(-1, len(r)) @ r.T).reshape_as(a)
        full.addmm_(a.T, s.float() - p)
        raw.baddbmm_(blocks(a, len(r)).mT, blocks(x.float() - p, len(r)))
        ps.add_((p * s).sum(0))
        pp.add_(p.square().sum(0))
    m = stats.solve(eta)
    lam = eta * stats.group_gram.diagonal(dim1=-2, dim2=-1).mean(-1)
    lam = lam.repeat_interleave(len(r))
    c = torch.where(pp + lam > 0, (ps + lam) / (pp + lam), 1.)
    paired = fuse(weight, r.T.expand_as(m))
    return m, {
        "paired": paired,
        "unpair": fuse(weight, m),
        "full": paired + weight.float() @ solve_delta(stats.gram, full, eta).T,
        "raw_x": fuse(weight, r.T + solve_delta(stats.group_gram, raw, eta)),
        "channel": fuse(weight.float() * c, r.T.expand_as(m)),
    }


def quantize(stats, candidates, m, damping, path):
    tensors = {"rotation": stats.r, "unpair_matrix": m.contiguous()}
    for name, w in candidates.items():
        q, scales = stats.gptq(w, damping)
        tensors[name + ".weight"] = q
        tensors[name + ".scale"] = scales
    save_file(tensors, path)
    saved = load_file(path, device=str(stats.r.device))
    if saved.keys() != tensors.keys() or any(not torch.equal(v, saved[k]) for k, v in tensors.items()):
        raise ValueError("GPTQ operands or scales changed on reload")
    return {name: saved[name + ".weight"] for name in candidates}


def measure(stats, validation, w, sizes, candidates, saved):
    # Keep the same FP32 dot product on both sides of weight rounding. Also
    # evaluate the actual BF16 GEMMs separately, including BF16 source output.
    def energies(y):
        return torch.stack([z.square().sum(dtype=torch.float64) for z in y.split(sizes, -1)])

    rows = []
    for x, s in validation:
        a = stats.activation(x)
        y = F.linear(s.float(), w.float())
        y_bf16 = F.linear(s, w).float()
        errors = []
        for name, continuous in candidates.items():
            q = saved[name]
            errors.append(torch.stack([energies(F.linear(a.float(), continuous) - y),
                                       energies(F.linear(a.float(), q.float()) - y),
                                       energies(F.linear(a, q).float() - y_bf16)]))
        rows.append((torch.stack(errors), torch.stack([energies(y), energies(y), energies(y_bf16)])))
    errors, energy = [torch.stack(batch) for batch in zip(*rows)]
    if not torch.isfinite(errors).all() or not torch.isfinite(energy).all() or (energy <= 0).any():
        raise ValueError("Invalid held-out output or reference energy")
    nmse = 100 * errors.sum(0) / energy.sum(0)
    result = {}
    for i, name in enumerate(candidates):
        result[name] = {metric: dict(zip(PROJECTIONS, values.tolist()))
                        for metric, values in zip(METRICS, nmse[i])}
        print(stats.target, name, result[name], flush=True)
    return {"nmse_percent": result, "methods": list(candidates), "metrics": METRICS,
            "projections": PROJECTIONS, "per_sequence_sse": errors.tolist(),
            "per_sequence_reference_energy": energy.tolist()}


@torch.inference_mode()
def run(source, calibration, output, eta, damping):
    if output.exists():
        raise FileExistsError(output)
    device = torch.device("cuda", torch.cuda.current_device())
    start = time.monotonic()
    train, val, corpus = inputs(calibration)
    with Checkpoint(source) as checkpoint:
        w, sizes, inv = qkv(checkpoint, device)
        emb = checkpoint.tensor("model.embed_tokens.weight").to(device)
        gain = checkpoint.tensor("model.layers.0.input_layernorm.weight").to(device)
        def sequences(samples):
            for sample in samples:
                x = F.embedding(sample.input_ids.to(device), emb)
                x = _rms_norm(x, gain, checkpoint.config["rms_norm_eps"])
                yield x, qdq_native_nvfp4(x, inv)
        report = {"source": checkpoint.source_id(), "path": str(source), "data": corpus,
                  "layer": 0, "qkv_sizes": sizes, "width": w.shape[1], "input_inverse": inv.item(),
                  "eta": eta, "gptq_damping": damping, "gptq_blocksize": 128, "tp": 1,
                  "device": torch.cuda.get_device_name(), "torch": torch.__version__,
                  "code": {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("unpair.py"))}}
        output.mkdir(parents=True)
        for target in ("hif4", "mxfp4"):
            stats = UnPair(w.shape[1], target, device)
            print(f"{target}: calibrating {len(train)} sequences", flush=True)
            m, candidates = fit(stats, sequences(train), w, eta)
            print(f"{target}: GPTQ on {stats.rows} calibration rows", flush=True)
            path = output / (target + ".safetensors")
            saved = quantize(stats, candidates, m, damping, path)
            report[target] = measure(stats, sequences(val), w, sizes, candidates, saved)
            report[target]["artifact_sha256"] = sha256(path)
            write_json(report[target], output / (target + ".json"))
    report["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    report["elapsed_seconds"] = time.monotonic() - start
    write_json(report, output / "report.json")
    print(f"Completed in {report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--eta", type=float, default=.01)
    parser.add_argument("--damping", type=float, default=.01)
    run(**vars(parser.parse_args()))
