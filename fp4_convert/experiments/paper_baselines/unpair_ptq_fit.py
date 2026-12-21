"""Layer-sequential PTQ with a fixed online transform and a calibrated inverse."""
from collections import defaultdict
from functools import partial

import torch

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from ..qwen3_mxfp4.fht32 import apply_fht32, fht32_matrix
from .fit import calibrate_block, fit
from .layers import LogicalExperts, Projection
from .mixh_fit import native_multipliers
from .unpair import accumulate_cross, blocks, fuse, solve_delta
from .unpair_ptq import activation
from .unpair_quant import (BLOCK, DAMPING, GPTAQ_ALPHA, GROUP, MR_GLOBAL, factors,
                           quantize_columns, reference_error)


def recipe(method):
    if method == "awq":
        return dict(awq_grid=20, scale_search="weight-only before H32", online_order="divide, transform, QDQ")
    detail = (dict(reference="native NVFP4 prefix", alpha=GPTAQ_ALPHA, activation_order=False)
              if method == "gptaq" else
              dict(activation_order="static", weight_global=MR_GLOBAL, observer="FP-Quant MSE",
                   search_iters=100, max_shrink=.8, error_norm=2.4))
    return dict(stats="a", block_size=BLOCK, damping_fraction=DAMPING, **detail)


def propagate(layer, hidden, kwargs, device):
    for i, state in enumerate(hidden):
        x = state.to(device)
        y = layer(x, **kwargs(x))
        if y.shape != x.shape or not torch.isfinite(y).all():
            raise ValueError(f"Invalid decoder output in sequence {i}")
        hidden[i] = y.cpu()


class NativeReference:
    """One independent NVFP4 forward per layer. Match the student's all-token expert coverage."""

    def __init__(self, layer, hidden, kwargs, device, scales):
        self.inputs = defaultdict(list)
        self.experts = {}
        self.scales = scales
        self.device = device

        # Keep expert hooks independent of the reference store, which holds
        # the expert modules for replay. Avoid a cycle retaining whole layers.
        def native_expert(node, args):
            return (qdq_native_nvfp4(args[0], scales[node.name]),)

        def record_experts(module, args):
            self.inputs[module].append(args[0].reshape(-1, args[0].shape[-1]).cpu())

        def native(node, args):
            s = qdq_native_nvfp4(args[0], scales[node.name])
            self.inputs[node.name].append(s.reshape(-1, s.shape[-1]).cpu())
            return (s,)

        handles = []
        for block in layer.modules():
            if isinstance(block, LogicalExperts):
                handles.append(block.register_forward_pre_hook(record_experts))
                for expert in block.experts:
                    for node in expert.values():
                        self.experts[node.name] = (block, expert)
            elif isinstance(block, Projection):
                block.weight_only = True
                if block.name in self.experts:
                    block.register_forward_pre_hook(native_expert)
                else:
                    handles.append(block.register_forward_pre_hook(native))
        try:
            propagate(layer, hidden, kwargs, device)
        finally:
            for handle in handles:
                handle.remove()

    def rows(self, name):
        if name not in self.experts:
            for s in self.inputs.pop(name):
                yield s.to(self.device)
            return
        block, expert = self.experts[name]
        for x in self.inputs[block]:
            x = x.to(self.device)
            if name.endswith(".down_proj"):
                x = block.activated(expert, x)
            yield qdq_native_nvfp4(x, self.scales[name])


def online(node, args, *, transform):
    return (activation(args[0], transform, node.channel_scale),)


def fit_group(nodes, inputs, target, method, parent_outputs=None, *, transform, eta, scales, teacher):
    first = nodes[0]
    device, width = first.weight.device, first.weight.shape[1]
    if (not inputs or not width or width % GROUP or target != "mxfp4" or
            any(n.weight_only or n.weight.shape[1] != width for n in nodes)):
        raise ValueError(f"Invalid PTQ group at {first.name}")
    multiplier = scales[first.name]
    if (not torch.isfinite(multiplier) or multiplier <= 0
            or any(not torch.equal(multiplier, scales[n.name]) for n in nodes)):
        raise ValueError(f"Inconsistent NVFP4 multipliers at {first.name}")
    record = dict(names=[n.name for n in nodes], sequences=len(inputs), tokens=sum(map(len, inputs)),
                  nvfp4_multiplier=multiplier.item())
    divisor = None
    if method == "awq":
        # Reuse the original 20-point, W-only parent/projection loss. Discard
        # the temporary quantized W: the inverse must fuse into the decoded W.
        originals = [n.weight.detach() for n in nodes]
        record.update(fit(nodes, inputs, target, method, parent_outputs))
        divisor = first.channel_scale
        for node, original in zip(nodes, originals, strict=True):
            node.weight.data = original
            node.target = None
    r = fht32_matrix(device=device) if transform != "none" else torch.eye(GROUP, device=device)
    if transform == "unpair":
        gram = r.new_zeros(width // GROUP, GROUP, GROUP)
        cross = torch.zeros_like(gram)
    if method != "awq":
        hessian = r.new_zeros(width, width)
    if method == "gptaq":
        native_cross = torch.zeros_like(hessian)
        references = teacher.rows(first.name)
    for rows in inputs:
        if rows.ndim != 2 or not len(rows) or rows.shape[1] != width:
            raise ValueError(f"Invalid calibration rows at {first.name}")
        x = rows.to(device)
        a = activation(x, transform, divisor).float()
        if transform == "unpair":
            s = qdq_native_nvfp4(x, multiplier)
            # D is the AWQ divisor. Fit A M to S D^-1 and fuse M into W D.
            if divisor is not None:
                s = s.float() / divisor
            ab = blocks(a, GROUP)
            gram.baddbmm_(ab.mT, ab)
            accumulate_cross(cross, a, s, r)
        if method != "awq":
            hessian.addmm_(a.T, a)
        if method == "gptaq":
            s_ref = next(references, None)
            if s_ref is None or s_ref.shape != a.shape or s_ref.dtype != torch.bfloat16:
                raise ValueError(f"Mismatched native rows at {first.name}")
            native_cross.addmm_(s_ref.float().T, a)

    matrix = r.T.expand(width // GROUP, -1, -1)
    if transform == "unpair":
        delta = solve_delta(gram, cross, eta)
        matrix = matrix + delta
        record["delta_norm"] = delta.norm().item()
    if method != "awq":
        hessian.mul_(2. / len(inputs))
        record["hessian_trace"] = hessian.trace().item()
        reference = None
        if method == "gptaq":
            if next(references, None) is not None:
                raise ValueError(f"Unexpected extra native sequence at {first.name}")
            reference = reference_error(native_cross.mul_(2. / len(inputs)), hessian, matrix)
            record["reference_error_norm"] = reference.norm().item()
        factors_for_group = factors(hessian, reference)
    for node in nodes:
        w = node.weight.detach().float()
        if divisor is not None:
            w = w * divisor
        fused = w if transform == "none" else apply_fht32(w)
        if transform == "unpair":
            fused.add_(fuse(w, delta))
        if method == "awq":
            q = activation(fused, "none")
        else:
            q, _ = quantize_columns(fused, *factors_for_group)
        node.weight.data = q
        node.weight_only = True
        node.register_forward_pre_hook(partial(online, transform=transform))
    return record


def fit_layer(layer, blocks, index, hidden, native, method, transform, eta):
    kwargs = partial(blocks.kwargs, index)
    if method == "awq" and transform == "none":
        # Match the existing single-method baseline, including its W-only
        # propagation during search. Enable activation QDQ for inference.
        records = calibrate_block(layer, hidden, kwargs, "mxfp4", method)
        propagate(layer, hidden, kwargs, blocks.device)
        for node in layer.modules():
            if isinstance(node, Projection):
                node.calibrating_awq = False
        return records
    scales = native_multipliers(layer, blocks.source)
    teacher = None
    if method == "gptaq":
        teacher = NativeReference(blocks.load(index), native, kwargs, blocks.device, scales)
    group = partial(fit_group, transform=transform, eta=eta, scales=scales, teacher=teacher)
    records = calibrate_block(layer, hidden, kwargs, "mxfp4", method, fit_group=group)
    propagate(layer, hidden, kwargs, blocks.device)
    return records
