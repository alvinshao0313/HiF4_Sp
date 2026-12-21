"""Use H32_mix on the activation side for both Q4Q MXFP4 checkpoints."""
import torch
from torch.nn import functional as F
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.hif4_runtime import trace_hif4_runtime_event

from .runtime import PaperConfig, TargetLinear
from .unpair import rotation, target_activation


@register_weight_loader_v2_supported_method
class H32Linear(TargetLinear):
    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        self.r = rotation("mxfp4", layer.weight.device)

    def apply(self, layer, x, bias=None):
        trace_hif4_runtime_event("paper_dense_apply", prefix=self.prefix, target="mxfp4", method="H32_mix")
        a = target_activation(x, self.r, "mxfp4")
        return F.linear(a, layer.weight, bias)


@register_quantization_config("q4q_h32_mix")
class H32Config(PaperConfig):
    def __init__(self, config):
        if (config.get("rotation") != "H32_mix" or config.get("target") != "mxfp4"
                or config.get("method") != "gptq" or len(set(config["nvfp4"])) != 200 or config.get("fp8")
                or config.get("weight_method") not in ("h32_mix_gptq", "h32_mix_unpair_gptq")):
            raise ValueError("Unexpected Q4Q H32_mix checkpoint")
        super().__init__(config)

    @classmethod
    def get_name(cls):
        return "q4q_h32_mix"

    def get_quant_method(self, layer, prefix):
        method = super().get_quant_method(layer, prefix)
        if isinstance(method, TargetLinear):
            return H32Linear(self, prefix)
        return method


if __name__ == "__main__":
    from ..e2e_diag_reconstruction.evaluation.vllm_runner import _patch_lm_eval_transformers
    from ..e2e_diag_reconstruction.evaluation.lm_eval_vllm import patch_lm_eval_vllm_generate_compat
    from .qa import evaluate
    torch.backends.cuda.matmul.allow_tf32 = False
    _patch_lm_eval_transformers()
    patch_lm_eval_vllm_generate_compat()
    evaluate()
