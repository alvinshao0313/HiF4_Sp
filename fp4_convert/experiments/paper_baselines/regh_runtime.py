"""Online RegH and HiF4 for the paper's dense and routed BF16 QDQ weights."""
from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_gather

from .regh import QUANT_METHOD, regh_operand, validate_config
from .runtime import PaperConfig


class RegHConfig(PaperConfig):
    def __init__(self, config):
        validate_config(config)
        super().__init__({**config, "method": "direct"})
        self.method = config["method"]

    @classmethod
    def get_name(cls):
        return QUANT_METHOD

    def activation(self, x, divisor=None, sharded=False):
        if divisor is not None:
            raise ValueError("RegH does not use a channel divisor")
        if sharded and x.shape[-1] % 64:
            # Nemotron down projections can split a G64 block even at TP2.
            width = x.shape[-1]
            full = tensor_model_parallel_all_gather(x.contiguous(), dim=-1)
            start = get_tensor_model_parallel_rank() * width
            return regh_operand(full).narrow(-1, start, width).contiguous()
        return regh_operand(x)
