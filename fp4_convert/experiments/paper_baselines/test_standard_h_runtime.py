"""CPU checks of standard Hadamard activation in real vLLM TP2 layers."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization import get_quantization_config

from . import entry  # Register the quantization config in each spawned worker.
from .checkpoint import Checkpoint
from .operands import operand
from .runtime import TargetExperts, TargetLinear
from .standard_h import QUANT_METHOD, make_config
from .standard_h_runtime import StandardHConfig
from .test_mixh_convert import source


NAME = "model.layers.0.self_attn.o_proj"
EXPERTS = "model.layers.0.mlp.experts"


def reference(x, target):
    # A dense Sylvester matrix checks the sign pattern and natural column order
    # independently of the runtime butterfly.
    width = {"hif4": 64, "mxfp4": 32}[target]
    h = torch.ones(1, 1)
    while h.shape[0] < width:
        h = torch.kron(h, torch.tensor([[1., 1.], [1., -1.]]))
    y = x.float().reshape(-1, width) @ (h / width**.5)
    return operand(y.reshape_as(x), target)


def check_shards(rank, store, specs):
    import vllm.platforms
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (destroy_distributed_environment, destroy_model_parallel,
                                  init_distributed_environment, initialize_model_parallel)
    from vllm.platforms.cpu import CpuPlatform

    vllm.platforms.current_platform = CpuPlatform()
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(world_size=2, rank=rank, local_rank=rank, backend="gloo",
                                     distributed_init_method=store)
        try:
            initialize_model_parallel(2, backend="gloo")
            for spec in specs:
                # A separate model context avoids sharing the same expert prefix.
                with set_current_vllm_config(VllmConfig()):
                    check_layers(rank, spec)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def check_layers(rank, spec):
    config = get_quantization_config(QUANT_METHOD).from_config(spec)
    target = config.target
    # 1856 is the N30 expert width. The other cases split a G64 or G32 block.
    for width in (1856, 15680 if target == "hif4" else 96):
        x = torch.arange(3 * width).view(3, width).remainder(31).sub(15).bfloat16()
        shard = x.chunk(2, -1)[rank]
        a = reference(x, target).chunk(2, -1)[rank]
        weight = torch.arange(8 * width).view(8, width).remainder(17).sub(8).bfloat16()
        layer = RowParallelLinear(width, 8, bias=False, quant_config=config, prefix=NAME,
                                  params_dtype=torch.bfloat16, reduce_results=False, return_bias=False)
        assert isinstance(layer.quant_method, TargetLinear)
        layer.weight.weight_loader(layer.weight, weight)
        layer.quant_method.process_weights_after_loading(layer)
        ref = torch.nn.functional.linear(a, weight.chunk(2, -1)[rank])
        torch.testing.assert_close(layer(shard), ref, rtol=0, atol=0)
        if width == 1856:
            moe = FusedMoE(2, 1, 2688, width, params_dtype=torch.bfloat16, quant_config=config, prefix=EXPERTS)
            assert isinstance(moe.quant_method, TargetExperts)
            local = moe.quant_method.config.activation(shard, sharded=True)
            torch.testing.assert_close(local, a, rtol=0, atol=0)


class TestStandardHRuntime(unittest.TestCase):
    def test_activation_and_tp(self):
        registered = get_quantization_config(QUANT_METHOD)
        self.assertIs(registered, StandardHConfig)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source(root / "source")
            with Checkpoint(root / "source") as ck:
                specs = [make_config(ck, method, "a", .01)
                         for method in ("h64_unpair_gptq", "h32_unpair_gptq")]
            for spec in specs:
                config = registered.from_config(spec)
                self.assertEqual(config.method, spec["method"])
                x = torch.arange(384).view(3, 128).remainder(29).sub(14).bfloat16()
                torch.testing.assert_close(config.activation(x), reference(x, config.target), rtol=0, atol=0)
                with self.assertRaises(ValueError):
                    config.activation(x, divisor=torch.ones(128))
                for change in ({"rotation": "MixH"}, {"seed": 1234}, {"group_size": 16}, {"nvfp4": [NAME]}):
                    with self.assertRaises(ValueError):
                        registered.from_config({**spec, **change})
            torch.multiprocessing.spawn(check_shards, args=((root / "store").as_uri(), specs), nprocs=2)


if __name__ == "__main__":
    unittest.main()
