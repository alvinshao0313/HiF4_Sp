"""HiF4 RegH block UnPair checkpoint and shared online operand."""
import math

import torch

from ..diag_gradient.r64_transform import apply_r64_g64
from .mixh import _scope_digest
from .operands import operand

METHOD = "regh_unpair_gptq"
QUANT_METHOD = "paper_regh"
ROTATION = dict(rotation="RegH", group_size=64, rotation_dtype="float32", norms_retained=True)


def regh_operand(x):
    if x.is_cuda:
        from vllm.model_executor.layers.quantization.hif4_transform_triton import hif4_r64_quantize_hifx4_triton

        return hif4_r64_quantize_hifx4_triton(x).bfloat16()
    return operand(apply_r64_g64(x, output_dtype=torch.float32), "hif4")


def check_options(method, stats, eta):
    if method != METHOD or stats != "a":
        raise ValueError("RegH block UnPair requires GPTQ statistics on A")
    if not isinstance(eta, (float, int)) or isinstance(eta, bool) or not math.isfinite(eta) or eta <= 0:
        raise ValueError("RegH UnPair requires a finite positive --eta")


def validate_config(config):
    check_options(config["method"], config["stats"], config["eta"])
    expected = dict(quant_method=QUANT_METHOD, target="hif4", seed=None,
                    storage="bf16_dequantized_operands", **ROTATION)
    if any(key not in config or config[key] != value for key, value in expected.items()):
        raise ValueError("Inconsistent RegH rotation or operand format")
    names = config["nvfp4"]
    if (not names or names != sorted(set(names)) or config["fp8"]
            or _scope_digest(names) != config["scope_sha256"]):
        raise ValueError("Invalid RegH projection scope")


def make_config(checkpoint, method, stats, eta):
    names = sorted(checkpoint.native)
    config = dict(quant_method=QUANT_METHOD, method=method, target="hif4", seed=None,
                  storage="bf16_dequantized_operands", stats=stats, eta=eta,
                  nvfp4=names, fp8=sorted(checkpoint.fp8), scope_sha256=_scope_digest(names),
                  kv_cache_quant_algo=checkpoint.quant.get("kv_cache_quant_algo"), **ROTATION)
    original = checkpoint.config.get("quantization_config", {})
    if "kv_cache_scheme" in original:
        config["kv_cache_scheme"] = original["kv_cache_scheme"]
    validate_config(config)
    return config
