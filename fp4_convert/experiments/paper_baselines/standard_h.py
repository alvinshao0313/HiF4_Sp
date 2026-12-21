"""Unsigned, natural-order H64/H32 block UnPair checkpoint contract."""
import math

from ..qwen3_mxfp4.format import SCALE_RULE
from .mixh import _scope_digest

QUANT_METHOD = "paper_standard_h"
TARGETS = {"h64_unpair_gptq": "hif4", "h32_unpair_gptq": "mxfp4"}
METHODS = tuple(TARGETS)


def rotation(method):
    target = TARGETS[method]
    size = 64 if target == "hif4" else 32
    spec = dict(rotation=f"H{size}", group_size=size, rotation_dtype="float32", norms_retained=True)
    if target == "mxfp4":
        spec["scale_rule"] = SCALE_RULE
    return spec


def check_options(method, stats, eta):
    if method not in TARGETS or stats != "a":
        raise ValueError("Standard H64/H32 block UnPair requires GPTQ statistics on A")
    if not isinstance(eta, (float, int)) or isinstance(eta, bool) or not math.isfinite(eta) or eta <= 0:
        raise ValueError("Standard H UnPair requires a finite positive --eta")


def validate_config(config):
    method = config["method"]
    check_options(method, config["stats"], config["eta"])
    expected = dict(quant_method=QUANT_METHOD, target=TARGETS[method], seed=None,
                    storage="bf16_dequantized_operands", **rotation(method))
    if (any(key not in config or config[key] != value for key, value in expected.items())
            or "input_sign_flips" in config):
        raise ValueError("Inconsistent standard Hadamard rotation or operand format")
    names = config["nvfp4"]
    if (not names or names != sorted(set(names)) or config["fp8"]
            or _scope_digest(names) != config["scope_sha256"]):
        raise ValueError("Invalid standard Hadamard projection scope")


def make_config(checkpoint, method, stats, eta):
    check_options(method, stats, eta)
    names = sorted(checkpoint.native)
    config = dict(quant_method=QUANT_METHOD, method=method, target=TARGETS[method], seed=None,
                  storage="bf16_dequantized_operands", stats=stats, eta=eta,
                  nvfp4=names, fp8=sorted(checkpoint.fp8), scope_sha256=_scope_digest(names),
                  kv_cache_quant_algo=checkpoint.quant.get("kv_cache_quant_algo"), **rotation(method))
    original = checkpoint.config.get("quantization_config", {})
    if "kv_cache_scheme" in original:
        config["kv_cache_scheme"] = original["kv_cache_scheme"]
    validate_config(config)
    return config
