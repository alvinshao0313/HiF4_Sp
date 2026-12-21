"""FP64 reference scoring of one shared rotation with a separate map per input block."""
import math

import torch

from ..fixed_rotations import mixh_operand
from ..qwen3_mxfp4.fht32 import fht32_matrix
from .regh import regh_operand
from .unpair import rotation
from .walsh import online_operand

WIDTH = {"hif4": 64, "mxfp4": 32}


def _check_masks(target, basis, masks):
    if (basis not in ("walsh", "fixed") or masks.ndim != 2 or not len(masks)
            or masks.shape[1] != WIDTH[target] or masks.dtype != torch.int8
            or not (masks.abs() == 1).all() or (basis == "fixed" and not (masks == 1).all())):
        raise ValueError("Expected int8 signs matching the rotation basis (fixed uses all +1)")


def _base(target, basis, device):
    if basis == "fixed":
        return rotation(target, device)
    if target == "mxfp4":
        return fht32_matrix(device=device)
    h2 = torch.tensor([[1., 1.], [1., -1.]], device=device, dtype=torch.float32)
    h = h2
    for _ in range(5):
        h = torch.kron(h, h2)
    return h * .125


def rotation_matrix(target, basis, signs):
    _check_masks(target, basis, signs.unsqueeze(0))
    return signs[:, None] * _base(target, basis, signs.device)


def activation(x, target, basis, signs):
    _check_masks(target, basis, signs.unsqueeze(0))
    if x.ndim != 2 or not len(x) or not x.shape[1] or x.shape[1] % len(signs):
        raise ValueError("Expected complete nonempty groups")
    if basis == "fixed":
        return (regh_operand if target == "hif4" else mixh_operand)(x)
    return online_operand((x.reshape(-1, len(signs)) * signs).view_as(x), target)


def _finish(gram, cross, paired, eta):
    # K has a zero diagonal only for a completely empty target block.
    lam = gram.diagonal(dim1=-2, dim2=-1).mean(-1) * eta
    empty = lam == 0
    if empty.all(1).any() or (empty & cross.ne(0).any((-2, -1))).any():
        raise ValueError("Missing target coverage or inconsistent zero block")
    k = gram.clone()
    k.diagonal(dim1=-2, dim2=-1).add_(lam.masked_fill(empty, 1.)[..., None])
    lower, info = torch.linalg.cholesky_ex(k)
    if info.any():
        raise ValueError(f"Failed Cholesky at [candidate, block] {info.nonzero().tolist()}")
    z = torch.linalg.solve_triangular(lower, cross, upper=False)
    delta = torch.linalg.solve_triangular(lower.mT, z, upper=True)
    gain = z.square().sum((-1, -2))
    penalty = lam * delta.square().sum((-1, -2))
    loss = paired - gain
    if not torch.isfinite(loss + penalty).all() or (loss < 0).any():
        raise ArithmeticError("Invalid regularized score, inspect FP64 paired residual and coverage")
    return loss, gain, penalty, delta


@torch.no_grad()
def score_rotations(batches, target, basis, masks, eta, *, batch_size=4, rows=8192):
    """Section 2.1. Each input pair is a frozen full-width (X,S) with matched rows.

    Only small [candidate,block,g,g] arrays survive the row loop. No projection
    weights, full-width Hessian or validation rows are involved in selection.
    """
    _check_masks(target, basis, masks)
    if not batches or min(rows, batch_size) <= 0 or not math.isfinite(eta) or eta <= 0:
        raise ValueError("Invalid scoring range, batch size or eta")
    device, g = masks.device, masks.shape[1]
    width = batches[0][0].shape[-1]
    if not width or width % g:
        raise ValueError("Rotation would split a group")
    for x, s in batches:
        if (x.ndim != 2 or x.shape != s.shape or x.shape[1] != width or not len(x)
                or x.device != device or s.device != device or x.dtype != s.dtype
                or x.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("Expected aligned full-width (X,S) operands")
    base = _base(target, basis, device)
    results = []
    for signs in masks.split(batch_size):
        n, p = len(signs), width // g
        r = (base * signs[:, :, None]).double()
        gram = torch.zeros(n, p, g, g, dtype=torch.float64, device=device)
        cross = torch.zeros_like(gram)
        paired = gram.new_zeros(n, p)
        for x, s in batches:
            for xx, ss in zip(x.split(rows), s.split(rows)):
                if basis == "fixed":
                    a = (regh_operand if target == "hif4" else mixh_operand)(xx)
                    a = a.unsqueeze(0).expand(n, -1, -1)
                else:
                    signed = xx.reshape(1, -1, g) * signs[:, None, :]
                    a = online_operand(signed.reshape(-1, width), target)
                ab = a.reshape(n, len(xx), p, g).transpose(1, 2).double()
                sb = ss.reshape(-1, p, g).transpose(0, 1).double()
                e = sb - ab @ r[:, None].mT
                gram.add_(ab.mT @ ab)
                cross.add_(ab.mT @ e)
                paired.add_(e.square().sum((-1, -2)))
        loss, gain, penalty, delta = _finish(gram, cross, paired, eta)
        # Unpenalized error and penalty are kept separate from the search objective.
        totals = torch.stack([v.sum(1) for v in (loss, paired, gain, loss - penalty, penalty,
                                                 delta.square().sum((-1, -2)))], 1)
        for values, by_block in zip(totals.tolist(), loss.tolist()):
            j, e2, improvement, reconstruction, regularizer, norm2 = values
            results.append(dict(score=j, paired=e2, gain=improvement, reconstruction=reconstruction,
                                penalty=regularizer, delta_norm=math.sqrt(norm2), blocks=by_block))
    return results
