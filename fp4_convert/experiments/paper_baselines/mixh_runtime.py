"""Online MixH and MXFP4 for the paper's dense and routed BF16 QDQ weights."""
from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_gather

from ..fixed_rotations import mixh_operand
from .mixh import QUANT_METHOD, validate_config
from .runtime import PaperConfig


class MixHConfig(PaperConfig):
    def __init__(self, config):
        validate_config(config)
        # All three methods export final BF16 operands without channel divisors.
        super().__init__({**config, "method": "direct"})
        self.method = config["method"]

    @classmethod
    def get_name(cls):
        return QUANT_METHOD

    def activation(self, x, divisor=None, sharded=False):
        if divisor is not None:
            raise ValueError("MixH does not use a channel divisor")
        if sharded and x.shape[-1] % 32:
            # Some Nemotron down projections split a G32 block at TP4.
            width = x.shape[-1]
            full = tensor_model_parallel_all_gather(x.contiguous(), dim=-1)
            start = get_tensor_model_parallel_rank() * width
            return mixh_operand(full).narrow(-1, start, width).contiguous()
        return mixh_operand(x)
