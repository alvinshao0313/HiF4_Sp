"""MXFP4 weight solvers for the UnPair compatibility study."""
import torch

from ..qwen3_mxfp4.format import MIDPOINTS, VALUES
from .calibration import MXGroupQuantizer


GROUP = 32
BLOCK = 128
DAMPING = .01
GPTAQ_ALPHA = .25
MR_GLOBAL = 4 / 3


def mr_scales(weight):
    """FP-Quant MSE observer on the original G32 groups, then E8M0 and global rescaling."""
    if weight.ndim != 2 or weight.shape[1] % GROUP or not torch.isfinite(weight).all():
        raise ValueError("MR-GPTQ requires finite, complete MXFP4 weight groups")
    midpoints, levels = weight.new_tensor(MIDPOINTS), weight.new_tensor(VALUES)
    scales = []
    # Bound the temporary E2M1 indices even for the wide FFN projections.
    for group in weight.unflatten(1, (-1, GROUP)).split(512):
        x = group.abs()
        maximum = x.amax(-1)
        start = (maximum / 6).masked_fill(maximum == 0, 1)
        best = torch.full_like(start, torch.inf)
        selected = start
        for i in range(100):
            scale = start * (1 - .8 * i / 100)
            u = x / scale.unsqueeze(-1)
            code = torch.bucketize(u, midpoints)
            ties = u == midpoints[code.clamp_max(6)]
            code += (ties & code.bitwise_and(1).bool()).long()
            error = (levels[code] * scale.unsqueeze(-1) - x).abs_().pow_(2.4).sum(-1)
            selected = torch.where(error < best, scale, selected)
            best = torch.minimum(best, error)
        _, exp = torch.frexp(6 * selected)
        effective = torch.ldexp(torch.ones_like(selected), (exp - 3).clamp(-127, 127)) * MR_GLOBAL
        scales.append(effective.masked_fill(maximum == 0, 1))
    return torch.cat(scales)


def reference_error(native_cross, hessian, matrix):
    """Return (Z-A)^T A in the coordinate system of the fused weight.

    Z M = S_native, hence M^T (Z^T A) = S_native^T A. Solve only G32
    systems, never invert the fused weight or construct token-by-output logits.
    The two statistics include the same 2 / number-of-sequences factor.
    """
    width = len(hessian)
    if (native_cross.shape != (width, width) or hessian.shape != native_cross.shape
            or matrix.shape != (width // GROUP, GROUP, GROUP) or width % GROUP):
        raise ValueError("Incompatible GPTAQ reference statistics or inverse transform")
    rhs = native_cross.reshape(-1, GROUP, width).double()
    z = torch.linalg.solve(matrix.mT.double(), rhs)
    residual = (matrix.mT.double() @ z - rhs).abs().amax()
    if not torch.isfinite(z).all() or residual > 1e-8 * rhs.abs().amax().clamp_min(1):
        raise ValueError("Unable to reproduce the native projection in the fused basis")
    return (z.reshape_as(hessian) - hessian.double()).float()


def factors(hessian, reference=None):
    """Share the Cholesky factor and the ordering or asymmetric correction across Q/K/V."""
    if (hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1] or len(hessian) % GROUP
            or not torch.isfinite(hessian).all() or not hessian.diagonal().sum() > 0):
        raise ValueError("Expected finite nonzero MXFP4 curvature")
    dead = hessian.diagonal() == 0
    order = None
    if reference is None:
        order = torch.argsort(hessian.diagonal(), descending=True, stable=True)
        h = hessian.index_select(0, order).index_select(1, order)
    else:
        if reference.shape != hessian.shape or not torch.isfinite(reference).all():
            raise ValueError("Invalid GPTAQ cross statistic")
        h = hessian.clone()
    diag = h.diagonal()
    diag.masked_fill_(diag == 0, 1)
    diag.add_(DAMPING * diag.mean())
    upper = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    correction = None
    if reference is not None:
        cross = reference.masked_fill(dead[None, :], 0)
        correction = GPTAQ_ALPHA * (cross @ upper.T).triu_(1) @ upper
        if not torch.isfinite(correction).all():
            raise ValueError("Nonfinite GPTAQ correction")
    return upper, dead, order, correction


def quantize_columns(weight, upper, dead, order, correction):
    """MR-GPTQ freezes groups before act-order. GPTAQ instead adds the asymmetric update."""
    if (order is None) == (correction is None):
        raise ValueError("Choose exactly one of MR-GPTQ and GPTAQ")
    if weight.ndim != 2 or weight.shape[1] != len(upper) or not torch.isfinite(weight).all():
        raise ValueError("Invalid continuous projection")
    quantizer = MXGroupQuantizer()
    if order is not None:
        scales = mr_scales(weight)
        quantizer.midpoints = weight.new_tensor(MIDPOINTS)
        quantizer.values = weight.new_tensor(VALUES)
        group_ids = order // GROUP
        work = weight.index_select(1, order)
        work.masked_fill_(dead[order], 0)
    else:
        work = weight.masked_fill(dead, 0)
        dynamic = []
    output = torch.empty_like(work)
    for start in range(0, len(upper), BLOCK):
        stop = min(start + BLOCK, len(upper))
        local = work[:, start:stop].clone()
        errors = torch.empty_like(local)
        if order is not None:
            block_scales = scales.index_select(1, group_ids[start:stop])
        for i, col in enumerate(range(start, stop)):
            if order is not None:
                quantizer.scale = block_scales[:, i]
            elif col % GROUP == 0:
                quantizer.find_params(work[:, col:col + GROUP])
                dynamic.append(quantizer.scale)
            w = local[:, i]
            rounded = quantizer(w)
            output[:, col] = rounded
            err = (w - rounded) / upper[col, col]
            errors[:, i] = err
            update = err[:, None] * upper[col, col:stop]
            if correction is not None:
                update -= w[:, None] * correction[col, col:stop]
            local[:, i:] -= update
        if stop < len(upper):
            update = errors @ upper[start:stop, stop:]
            if correction is not None:
                # GPTAQ's lazy update uses the completed local block.
                update -= local @ correction[start:stop, stop:]
            work[:, stop:] -= update
    if order is not None:
        output = output.index_select(1, order.argsort())
    else:
        scales = torch.stack(dynamic, 1)
    q = output.bfloat16()
    if (not torch.isfinite(q).all() or not torch.isfinite(scales).all() or (scales <= 0).any()
            or scales.shape != (len(weight), len(upper) // GROUP)):
        raise ValueError("Invalid MXFP4 quantized weights or scales")
    return q, scales
