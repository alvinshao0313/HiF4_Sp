"""Online standard H64/HiF4 and H32/MXFP4 for block UnPair checkpoints."""
from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_gather

from .runtime import PaperConfig
from .standard_h import QUANT_METHOD, validate_config
from .walsh import online_operand


class StandardHConfig(PaperConfig):
    def __init__(self, config):
        validate_config(config)
        super().__init__({**config, "method": "direct"})
        self.method = config["method"]
        self.group_size = config["group_size"]

    @classmethod
    def get_name(cls):
        return QUANT_METHOD

    def activation(self, x, divisor=None, sharded=False):
        if divisor is not None:
            raise ValueError("Standard Hadamard UnPair does not use a channel divisor")
        width = x.shape[-1]
        if sharded and width % self.group_size:
            # Nemotron TP2 can split the middle H64 across the two down-projection shards.
            full = tensor_model_parallel_all_gather(x.contiguous(), dim=-1)
            start = get_tensor_model_parallel_rank() * width
            return online_operand(full, self.target).narrow(-1, start, width).contiguous()
        return online_operand(x, self.target)
