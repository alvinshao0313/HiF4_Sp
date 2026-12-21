"""Fixed right transforms used in the paper, backed by the experiment kernels.

RegH is the 64-dimensional regular Hadamard transform. MixH flips rows
0, 1, 4, 21 of the original R32. These names describe the matrices, not
the target formats or the checkpoint serialization keys.
"""

import torch

from .diag_gradient.r64_transform import r64_matrix as regh_matrix
from .qwen3_mxfp4.format import dequantize, quantize
from .qwen3_mxfp4_r16x2.transform import apply_r16x2, r16x2_matrix

__all__ = ["regh_matrix", "mixh_matrix", "apply_mixh", "mixh_operand"]

_MIXH_FLIPS = (0, 1, 4, 21)


def mixh_matrix(*, device: torch.device | str | None = None) -> torch.Tensor:
    """Return the FP32 MixH used by UnPair, in input-by-output order."""
    matrix = r16x2_matrix(device=device)
    matrix[list(_MIXH_FLIPS)] *= -1
    return matrix


def _check_mixh_input(x):
    if x.dtype not in (torch.bfloat16, torch.float32) or x.ndim < 1 or not x.shape[-1] or x.shape[-1] % 32:
        raise ValueError("MixH requires BF16/FP32 inputs with positive width divisible by 32")


def apply_mixh(x: torch.Tensor) -> torch.Tensor:
    """Right-multiply every 32-wide input or [out, in] weight block in FP32."""
    _check_mixh_input(x)
    # MixH = D @ R32. Flip input lanes before the staged transform.
    blocks = x.reshape(-1, 32).to(torch.float32, copy=True)
    blocks[:, _MIXH_FLIPS] *= -1
    return apply_r16x2(blocks).reshape_as(x)


def mixh_operand(x: torch.Tensor) -> torch.Tensor:
    """Rotate in FP32, then apply MXFP4 G32 QDQ and return a BF16 operand."""
    _check_mixh_input(x)
    if x.is_cuda:
        from .qwen3_mxfp4_r16x2.kernels import activation_qdq

        return activation_qdq(x.reshape(-1, x.shape[-1]), "mixh").reshape_as(x)
    if not x.numel():
        return torch.empty_like(x, dtype=torch.bfloat16)
    return dequantize(*quantize(apply_mixh(x)))
