"""Checkpoint contract shared by MixH export and the vLLM worker."""
import hashlib
import math

from ..qwen3_mxfp4.format import SCALE_RULE

METHODS = ("mixh", "mixh_gptq", "mixh_unpair_gptq")
QUANT_METHOD = "paper_mixh"
ROTATION = dict(rotation="MixH", group_size=32, input_sign_flips=[0, 1, 4, 21],
                rotation_dtype="float32", scale_rule=SCALE_RULE, norms_retained=True)


def check_options(method, stats, eta):
    if method not in METHODS:
        raise ValueError(f"Unknown MixH method: {method}")
    if method == "mixh":
        if stats is not None:
            raise ValueError("Direct MixH rounding does not collect GPTQ statistics")
    elif stats not in ("a", "xr"):
        raise ValueError("Select GPTQ statistics explicitly with --stats a or --stats xr")
    if method == "mixh_unpair_gptq":
        if not isinstance(eta, (float, int)) or isinstance(eta, bool) or not math.isfinite(eta) or eta <= 0:
            raise ValueError("MixH UnPair requires a finite positive --eta")
    elif eta is not None:
        raise ValueError("Only MixH UnPair takes --eta")


def _scope_digest(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def validate_config(config):
    check_options(config["method"], config["stats"], config["eta"])
    expected = dict(quant_method=QUANT_METHOD, target="mxfp4", seed=None,
                    storage="bf16_dequantized_operands", **ROTATION)
    if any(key not in config or config[key] != value for key, value in expected.items()):
        raise ValueError("Inconsistent MixH rotation or operand format")
    names = config["nvfp4"]
    if (not names or names != sorted(set(names)) or config["fp8"]
            or _scope_digest(names) != config["scope_sha256"]):
        raise ValueError("Invalid MixH projection scope")


def make_config(checkpoint, method, stats, eta):
    names = sorted(checkpoint.native)
    config = dict(quant_method=QUANT_METHOD, method=method, target="mxfp4", seed=None,
                  storage="bf16_dequantized_operands", stats=stats, eta=eta,
                  nvfp4=names, fp8=sorted(checkpoint.fp8), scope_sha256=_scope_digest(names),
                  kv_cache_quant_algo=checkpoint.quant.get("kv_cache_quant_algo"), **ROTATION)
    original = checkpoint.config.get("quantization_config", {})
    if "kv_cache_scheme" in original:
        config["kv_cache_scheme"] = original["kv_cache_scheme"]
    validate_config(config)
    return config
