"""Sequential GPTQ and block UnPair GPTQ for fixed rotations."""
from functools import partial

import torch

from HiFloat4.hif4gptq.gptq.gptq_utils import GPTQ
from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from ..fixed_rotations import apply_mixh, mixh_matrix, mixh_operand, regh_matrix
from ..qwen3_mxfp4.fht32 import apply_fht32
from . import mixh, regh, standard_h
from .fit import calibrate_block
from .layers import LogicalExperts, Projection
from .unpair import GroupScales, accumulate_cross, blocks, fuse, solve_delta


def native_multipliers(layer, source):
    """Return the actual NVFP4 quantization multipliers used by the source runtime."""
    multipliers = {}
    for node in layer.modules():
        if not isinstance(node, Projection) or node.fp8:
            continue
        if source.compressed:
            # The compressed-tensors release already stores the multiplier.
            key = node.name + ".input_scale"
            value = source.reader(source.weights[key]).get_tensor(source.storage_keys[key])
            multipliers[node.name] = value.reshape(()).to(node.weight.device)
        else:
            multipliers[node.name] = node.input_scale.reciprocal()
    if not source.compressed:
        # ModelOpt emulation uses one global scale for each of the two MoE GEMMs.
        # In particular Q30's individual expert down scales are different.
        for group in layer.modules():
            if isinstance(group, LogicalExperts):
                for down in (False, True):
                    nodes = [node for expert in group.experts for name, node in expert.items()
                             if (name == "down_proj") == down]
                    value = torch.stack([n.input_scale for n in nodes]).max().reciprocal()
                    for node in nodes:
                        multipliers[node.name] = value
    return multipliers


def online(node, args, *, operand=mixh_operand):
    return (operand(args[0]),)


@torch.no_grad()
def fit_group(nodes, inputs, target, method, parent_outputs=None, *, stats, eta, multipliers):
    """Collect GPTQ curvature once per fused input, keeping the UnPair objective fixed."""
    standard = method in standard_h.METHODS
    hi = method == regh.METHOD or standard_h.TARGETS.get(method) == "hif4"
    rotation = standard_h if standard else (regh if hi else mixh)
    rotation.check_options(method, stats, eta)
    g = 64 if hi else 32
    if standard:
        from .joint_rotation import rotation_matrix
        from .walsh import online_operand
        operand = partial(online_operand, target=target)
    else:
        operand = regh.regh_operand if hi else mixh_operand
    if (target != ("hif4" if hi else "mxfp4") or method == "mixh"
            or parent_outputs is not None or not nodes or not inputs):
        raise ValueError(f"Expected a nonempty GPTQ projection group matching {method}")
    first = nodes[0]
    device, width = first.weight.device, first.weight.shape[1]
    if not width or width % g or any(n.weight.shape[1] != width or n.weight_only or n.fp8 for n in nodes):
        raise ValueError(f"Incompatible {method} projection group at {first.name}")
    unpair = standard or hi or method == "mixh_unpair_gptq"
    if unpair:
        scale = multipliers[first.name]
        if (not torch.isfinite(scale) or scale <= 0
                or any(not torch.equal(multipliers[n.name], scale) for n in nodes)):
            raise ValueError(f"Inconsistent NVFP4 activation scales at {first.name}")
        if standard:
            r = rotation_matrix(target, "walsh", torch.ones(g, dtype=torch.int8, device=device))
        else:
            r = regh_matrix(device=device) if hi else mixh_matrix(device=device)
        gram = r.new_zeros(width // g, g, g)
        cross = torch.zeros_like(gram)
    h = GPTQ(first)
    for rows in inputs:
        if rows.ndim != 2 or not len(rows) or rows.shape[1] != width:
            raise ValueError(f"Invalid calibration rows at {first.name}")
        x = rows.to(device)
        if unpair or stats == "a":
            a = operand(x).float()
        h.add_batch(a if stats == "a" else apply_mixh(x), None)
        if unpair:
            ab = blocks(a, g)
            gram.baddbmm_(ab.mT, ab)
            accumulate_cross(cross, a, qdq_native_nvfp4(x, scale), r)
    trace = h.H.diagonal().sum().item()
    if h.nsamples != len(inputs) or not torch.isfinite(h.H).all() or not trace > 0:
        raise ValueError(f"Invalid GPTQ statistics at {first.name}")
    record = dict(names=[n.name for n in nodes], tokens=sum(map(len, inputs)),
                  sequences=h.nsamples, hessian_trace=trace)
    if unpair:
        delta = solve_delta(gram, cross, eta)
        record.update(delta_norm=delta.norm().item(), nvfp4_multiplier=scale.item())
    for node in nodes:
        if hi:
            # Match the Q4Q RegH implementation's single FP32 multiplication.
            w = fuse(node.weight, r.T + delta)
        else:
            # Match the C3 reference: staged FP32 W R, then the correction.
            w = apply_fht32(node.weight) if standard else apply_mixh(node.weight)
            if unpair:
                w.add_(fuse(node.weight, delta))
        node.weight.data = w
        block = GPTQ(node)
        block.H, block.nsamples = h.H.clone(), h.nsamples
        block.quantizer = GroupScales(target)
        block.fasterquant(blocksize=128, groupsize=g, percdamp=.01)
        q = node.weight.detach().bfloat16()
        scales = torch.cat(block.quantizer.scales, dim=1)
        # HiF4 records the effective scale of each inner G4 in the outer G64.
        exact = (torch.equal(scales, scales.bfloat16().float()) if hi else
                 torch.equal(scales.log2(), scales.log2().round()))
        if (not torch.isfinite(q).all() or not torch.equal(q.float(), node.weight)
                or scales.shape != (len(q), width // (4 if hi else 32)) or not torch.isfinite(scales).all()
                or not (scales > 0).all() or not exact):
            raise ValueError(f"Invalid {target} GPTQ result at {node.name}")
        node.weight.data = q
        node.weight_only = True
        node.register_forward_pre_hook(partial(online, operand=operand))
    return record


def fit_parallel_experts(experts, inputs, target, method, *, stats, eta, multipliers):
    """Split independent experts, keeping the same full input and ModelOpt scales."""
    from concurrent.futures import ThreadPoolExecutor

    nodes = list(experts.experts)
    if len(nodes) < 2 or nodes[0]["up_proj"].weight.device != torch.device("cuda:0"):
        raise ValueError("Expected multiple experts on the first visible GPU")

    @torch.inference_mode()
    def fit_half(rank, subset):
        device = torch.device("cuda", rank)
        with torch.cuda.device(device):
            for expert in subset:
                expert.to(device)
            scales = {n.name: multipliers[n.name].to(device) for e in subset for n in e.values()}
            xs = [x.to(device) for x in inputs]
            fit = partial(fit_group, target=target, method=method, stats=stats, eta=eta, multipliers=scales)
            # Gate and up have identical X, S and A across these experts. Their
            # weights still go through distinct GPTQ calls with independent H clones.
            first = [e[k] for e in subset for k in ("gate_proj", "up_proj") if k in e]
            records = [fit(first, xs)]
            print(f"{first[0].name}: GPU {rank} fitted {len(first)} shared-input projections", flush=True)
            for i, expert in enumerate(subset, 1):
                inner = [experts.activated(expert, x) for x in xs]
                records.append(fit([expert["down_proj"]], inner))
                del inner
                if i % 16 == 0 or i == len(subset):
                    print(f"GPU {rank} fitted {i}/{len(subset)} expert down projections", flush=True)
            for expert in subset:
                expert.to("cuda:0")
            return records

    mid = len(nodes) // 2
    with ThreadPoolExecutor(max_workers=1) as pool:
        other = pool.submit(fit_half, 1, nodes[mid:])
        records = fit_half(0, nodes[:mid])
        records.extend(other.result())
    return records


def fit_layer(layer, blocks, index, hidden, method, stats, eta, *, expert_parallel=False):
    target = standard_h.TARGETS.get(method, "hif4" if method == regh.METHOD else "mxfp4")
    unpair = method in (*standard_h.METHODS, "mixh_unpair_gptq", regh.METHOD)
    multipliers = native_multipliers(layer, blocks.source) if unpair else None
    fit = partial(fit_group, stats=stats, eta=eta, multipliers=multipliers)
    kwargs = partial(blocks.kwargs, index)
    parallel = (partial(fit_parallel_experts, stats=stats, eta=eta, multipliers=multipliers)
                if expert_parallel else None)
    records = calibrate_block(layer, hidden, kwargs, target, method, fit_group=fit, fit_experts=parallel)
    # Propagate the simulated target through the real router to get the next layer's X.
    for i, state in enumerate(hidden):
        x = state.to(blocks.device)
        y = layer(x, **kwargs(x))
        if y.shape != x.shape or not torch.isfinite(y).all():
            raise ValueError(f"Invalid output at layer {index}, sequence {i}")
        hidden[i] = y.cpu()
    return records
