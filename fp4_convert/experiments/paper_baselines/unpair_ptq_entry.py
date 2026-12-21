"""Register the compatibility-study checkpoints in vLLM and its worker processes."""
import hashlib
import runpy

import torch
from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_gather
from vllm.model_executor.layers.quantization import register_quantization_config

from .runtime import PaperConfig
from .unpair_ptq import QUANT_METHOD, activation, validate_config


@register_quantization_config(QUANT_METHOD)
class UnPairPTQConfig(PaperConfig):
    def __init__(self, config):
        validate_config(config)
        super().__init__({**config, "method": "awq" if config["method"] == "awq" else "direct"})
        self.method = config["method"]
        self.transform = config["transform"]
        self.divisors_sha256 = config.get("divisors_sha256")

    @classmethod
    def get_name(cls):
        return QUANT_METHOD

    def maybe_update_config(self, model_name):
        super().maybe_update_config(model_name)
        if self.method == "awq":
            with self.scale_path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != self.divisors_sha256:
                    raise ValueError("AWQ input divisors do not match this checkpoint")

    def divisor(self, prefix, device):
        scale = super().divisor(prefix, device)
        if scale is not None and (scale.ndim != 1 or scale.dtype != torch.float32
                                  or not torch.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError(f"Invalid AWQ input divisor for {prefix}")
        return scale

    def activation(self, x, divisor=None, sharded=False):
        if (divisor is not None) != (self.method == "awq"):
            raise ValueError("Only AWQ requires channel divisors")
        width = x.shape[-1]
        if sharded and width % 32:
            full = tensor_model_parallel_all_gather(x.contiguous(), dim=-1)
            start = get_tensor_model_parallel_rank() * width
            return activation(full, self.transform, divisor).narrow(-1, start, width).contiguous()
        if sharded and divisor is not None and divisor.shape[-1] != width:
            divisor = divisor.narrow(-1, get_tensor_model_parallel_rank() * width, width)
        return activation(x, self.transform, divisor)


if __name__ == "__main__":
    runpy.run_module(f"{__package__}.entry", run_name="__main__")
