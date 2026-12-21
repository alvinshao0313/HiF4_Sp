"""UnPair for one NVFP4 projection or a group sharing the same X, S and A."""
import math
from types import SimpleNamespace

import torch

from HiFloat4.hif4gptq.gptq.gptq_utils import GPTQ, WeightHiFxQuantizer
from ..diag_gradient.r64_transform import r64_matrix
from ..qwen3_mxfp4_r16x2.transform import r16x2_matrix
from .calibration import MXGroupQuantizer
from .operands import operand


def gptq_options(*, unpair, stats=None, eta=None):
    """Resolve omitted conversion options only. Explicit statistics are used for ablations."""
    if stats is None:
        stats = "a" if unpair else "xr"
    if stats not in ("xr", "a"):
        raise ValueError("GPTQ statistics must use xr or a")
    if unpair:
        if eta is None:
            eta = .01
        if isinstance(eta, bool) or not math.isfinite(eta) or eta <= 0:
            raise ValueError("UnPair eta must be finite and positive")
    elif eta is not None:
        raise ValueError("Paired GPTQ takes no UnPair eta")
    return stats, eta


def rotation(target, device):
    if target == "hif4":
        return r64_matrix(device=device)
    if target == "mxfp4":
        # H32_mix flips input rows of R32. In particular R != R.T.
        r = r16x2_matrix(device=device)
        r[[0, 1, 4, 21]] *= -1
        return r
    raise ValueError(f"Unknown UnPair target {target}")


def target_activation(x, r, target):
    """The same online transform is used for calibration and inference."""
    g = len(r)
    if x.shape[-1] % g:
        raise ValueError("Rotation splits an input group")
    rotated = (x.float().reshape(-1, g) @ r).reshape_as(x)
    return operand(rotated, target)


def blocks(x, g):
    """[rows, d] -> [d/g, rows, g] in contiguous input-channel groups."""
    return x.unflatten(1, (-1, g)).transpose(0, 1)


def accumulate_cross(cross, a, s, r):
    ab = blocks(a.float(), len(r))
    error = blocks(s.float(), len(r)) - ab @ r.T
    cross.baddbmm_(ab.mT, error)


def fuse(weight, matrices):
    """Apply M on the left of W.T without materializing a d by d transform."""
    g = matrices.shape[-1]
    if weight.ndim != 2 or matrices.shape != (weight.shape[1] // g, g, g) or weight.shape[1] % g:
        raise ValueError("Weight width and UnPair blocks disagree")
    w = blocks(weight.to(matrices.dtype), g)
    return torch.bmm(w, matrices.mT).transpose(0, 1).reshape_as(weight).contiguous()


def solve_delta(gram, cross, eta):
    """Solve (G + lambda I) D = A.T E. Empty groups keep D=0."""
    if not math.isfinite(eta) or eta <= 0:
        raise ValueError("UnPair eta must be finite and positive")
    if not torch.isfinite(gram).all() or not torch.isfinite(cross).all():
        raise ValueError("Nonfinite UnPair statistics")
    # Only the small solves use double precision. Never damp the GPTQ Gram in place.
    k = gram.to(torch.float64, copy=True)
    diag = k.diagonal(dim1=-2, dim2=-1)
    lam = eta * diag.mean(-1)
    empty = lam == 0
    if torch.any(empty & (cross != 0).any(dim=(-1, -2))):
        raise ValueError("Zero Gram with nonzero cross statistics")
    diag.add_(lam.masked_fill(empty, 1).unsqueeze(-1))
    return torch.cholesky_solve(cross.double(), torch.linalg.cholesky(k)).to(gram.dtype)


class UnPair:
    """Stream sequences, sharing A.T A with GPTQ and adding only d*g cross terms."""

    def __init__(self, width, target, device):
        self.target = target
        self.r = rotation(target, device)
        g = len(self.r)
        if width <= 0 or width % g:
            raise ValueError(f"Expected positive input width divisible by {g}")
        self.gram = self.r.new_zeros(width, width)
        self.cross = self.r.new_zeros(width // g, g, g)
        self.sequences = self.rows = 0

    @property
    def group_gram(self):
        g = len(self.r)
        return self.gram.unfold(0, g, g).unfold(1, g, g).diagonal(dim1=0, dim2=1).movedim(-1, 0)

    def activation(self, x):
        return target_activation(x, self.r, self.target)

    @torch.no_grad()
    def add(self, a, s):
        """A and S are the actual target and source operands of the same rows."""
        if a.ndim != 2 or a.shape != s.shape or a.shape[1] != len(self.gram) or not len(a):
            raise ValueError("Expected matching nonempty target and source activation matrices")
        a = a.float()
        self.gram.addmm_(a.T, a)
        accumulate_cross(self.cross, a, s, self.r)
        self.rows += len(a)
        self.sequences += 1

    def solve(self, eta=0.01):
        return self.r.T + solve_delta(self.group_gram, self.cross, eta)

    @torch.no_grad()
    def gptq(self, weight, damping=0.01):
        """Quantize one continuous [out,in] target and keep the actual frozen scales."""
        if not math.isfinite(damping) or damping <= 0:
            raise ValueError("GPTQ damping must be finite and positive")
        if weight.ndim != 2 or weight.shape[1] != len(self.gram) or not torch.isfinite(weight).all():
            raise ValueError("Expected a finite weight with the calibrated input width")
        if not self.sequences or not torch.isfinite(self.gram).all() or not self.gram.diagonal().sum() > 0:
            raise ValueError("GPTQ needs nonzero activation coverage")
        matrix = torch.nn.Parameter(weight.float(), requires_grad=False)
        block = GPTQ(SimpleNamespace(weight=matrix))
        # Match GPTQ.add_batch's normalization. fasterquant mutates its Hessian.
        block.H = self.gram * (2.0 / self.sequences)
        block.nsamples = self.sequences
        block.quantizer = GroupScales(self.target)
        block.fasterquant(blocksize=128, groupsize=len(self.r), percdamp=damping)
        q = matrix.detach().bfloat16()
        scales = torch.cat(block.quantizer.scales, dim=1)
        if not torch.isfinite(q).all() or not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Invalid GPTQ result")
        return q, scales


class GroupScales:
    """Record effective G4 (HiF4) or G32 (MXFP4) scales as GPTQ visits each group."""

    def __init__(self, target):
        self.impl = WeightHiFxQuantizer("hifx4") if target == "hif4" else MXGroupQuantizer()
        self.scales = []

    def ready(self):
        return self.impl.ready()

    def find_params(self, weights):
        self.impl.find_params(weights)
        if isinstance(self.impl, MXGroupQuantizer):
            self.scales.append(self.impl.scale[:, None])
        else:
            self.scales.append(self.impl._cached_scale[:, ::4].contiguous())

    def __call__(self, column):
        return self.impl(column)
