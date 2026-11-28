"""Natural-order normalized Walsh–Hadamard rotation immediately before target QDQ."""
import torch
from vllm.triton_utils import tl, triton
from vllm.model_executor.layers.quantization.hif4_triton import _hif4_fake_quant_block_tl

from ..qwen3_mxfp4.fht32 import apply_fht32
from ..qwen3_mxfp4.kernels import _h2_stage, activation_kernel


@triton.jit
def _walsh_hif4(x_ptr, out_ptr):
    lane = tl.arange(0, 64)
    offsets = 64 * tl.program_id(0) + lane
    x = tl.load(x_ptr + offsets).to(tl.float32)
    for stage in tl.static_range(6):
        x = _h2_stage(x, lane, 1 << stage)
    q = _hif4_fake_quant_block_tl(x * 0.125, lane < 64, 64)
    tl.store(out_ptr + offsets, q)


def online_operand(x, target):
    size = {"mxfp4": 32, "hif4": 64}[target]
    if x.ndim < 1 or x.shape[-1] % size:
        raise ValueError(f"Input width must contain complete Walsh blocks of {size}")
    if not x.is_cuda:
        from .operands import operand
        if size == 32:
            rotated = apply_fht32(x)
        else:
            values = x.float()
            for stride in (1, 2, 4, 8, 16, 32):
                left, right = values.reshape(-1, 2, stride).unbind(1)
                values = torch.stack((left + right, left - right), 1)
            rotated = (values * 0.125).reshape_as(x)
        return operand(rotated, target)
    flat = x.contiguous().reshape(-1, x.shape[-1])
    result = torch.empty_like(flat, dtype=torch.bfloat16)
    if flat.numel():
        if target == "mxfp4":
            activation_kernel[(flat.shape[0], flat.shape[1] // 32)](
                flat, result, result, result, result, flat.shape[1], False, False,
                FHT32=True, num_warps=1, enable_fp_fusion=False)
        else:
            _walsh_hif4[(flat.numel() // 64,)](flat, result, num_warps=4, enable_fp_fusion=False)
    return result.reshape(x.shape)
