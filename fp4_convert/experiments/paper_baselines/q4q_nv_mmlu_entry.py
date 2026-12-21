"""Keep QUASAR's shared GDN scale when vLLM loads QKV as three logical shards."""
import json
import os

import torch
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 import (
    CompressedTensorsW4A4Fp4,
)
from fp4_convert.experiments.paper_baselines.runtime import bind_fused_scales

_create = CompressedTensorsW4A4Fp4.create_weights
_process = CompressedTensorsW4A4Fp4.process_weights_after_loading
_scales = ("weight_global_scale", "input_global_scale")


def create_weights(self, layer, **kwargs):
    _create(self, layer, **kwargs)
    if len(layer.logical_widths) == 4:
        # vLLM's default PerTensorScaleParameter tuple loader only fills slot 0.
        bind_fused_scales(layer, _scales)


def process_weights(self, layer):
    record = {"prefix": layer.prefix, "widths": layer.logical_widths}
    for k in _scales:
        value = getattr(layer, k)
        if not (torch.isfinite(value).all() and (value > 0).all() and (value == value[0]).all()):
            raise ValueError(f"Inconsistent native {k} on {layer.prefix}")
        record[k] = value.tolist()
    _process(self, layer)
    with open(os.environ["HIF4_RUNTIME_TRACE_JSONL"], "a") as out:
        print(json.dumps(record), file=out)


# Apply in the spawned engine as well as the launcher. Keep the installed
# compressed-tensors decoder and its W4A4 emulation kernel unchanged.
CompressedTensorsW4A4Fp4.create_weights = create_weights
CompressedTensorsW4A4Fp4.process_weights_after_loading = process_weights


if __name__ == "__main__":
    from fp4_convert.experiments.e2e_diag_reconstruction.evaluation.vllm_runner import (
        _patch_lm_eval_transformers,
    )
    from fp4_convert.experiments.e2e_diag_reconstruction.evaluation.lm_eval_vllm import (
        patch_lm_eval_vllm_generate_compat,
    )
    from fp4_convert.experiments.paper_baselines.qa import evaluate

    _patch_lm_eval_transformers()
    patch_lm_eval_vllm_generate_compat()
    evaluate()
