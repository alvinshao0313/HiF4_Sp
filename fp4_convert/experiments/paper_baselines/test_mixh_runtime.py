"""Exercise the registered MixH config and real vLLM row shards on CPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization import get_quantization_config

from ..fixed_rotations import mixh_operand
from . import entry  # Registers the config in the parent and spawned workers.
from .checkpoint import Checkpoint
from .mixh import make_config
from .mixh_runtime import MixHConfig
from .runtime import TargetExperts, TargetLinear


NAME = "model.layers.0.self_attn.o_proj"
EXPERTS = "model.layers.0.mlp.experts"


def source(folder):
    names = [NAME] + [f"{EXPERTS}.{i}.{proj}_proj" for i in range(2) for proj in ("gate", "up", "down")]
    values = {}
    for name in names:
        rows = 8 if name == NAME else 96
        values[name + ".weight"] = torch.zeros(rows, 48, dtype=torch.uint8)
        values[name + ".weight_scale"] = torch.ones(rows, 6).to(torch.float8_e4m3fn)
        values[name + ".weight_scale_2"] = torch.tensor(0.5)
        values[name + ".input_scale"] = torch.tensor(0.25)
    shard = "model-00001-of-00001.safetensors"
    save_file(values, folder / shard)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(values, shard)}))
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))
    (folder / "hf_quant_config.json").write_text(json.dumps({"quantization": {"quant_algo": "NVFP4", "group_size": 16}}))
    return Checkpoint(folder)


def check_shard(rank, store, metadata):
    import vllm.platforms
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (destroy_distributed_environment, destroy_model_parallel,
                                  init_distributed_environment, initialize_model_parallel)
    from vllm.platforms.cpu import CpuPlatform

    # Select the CPU communicator only in these isolated Gloo workers.
    vllm.platforms.current_platform = CpuPlatform()
    config = get_quantization_config("paper_mixh").from_config(metadata)
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(world_size=2, rank=rank, local_rank=rank, backend="gloo",
                                     distributed_init_method=store)
        try:
            initialize_model_parallel(2, backend="gloo")
            # 48 columns per rank. The middle G32 must be transformed jointly.
            x = torch.arange(288).view(3, 96).remainder(31).bfloat16()
            weight = mixh_operand(torch.arange(768).view(8, 96).remainder(17).float())
            layer = RowParallelLinear(96, 8, bias=False, quant_config=config, prefix=NAME,
                                      params_dtype=torch.bfloat16, reduce_results=False, return_bias=False)
            assert isinstance(layer.quant_method, TargetLinear)
            layer.weight.weight_loader(layer.weight, weight)
            layer.quant_method.process_weights_after_loading(layer)
            local = layer(x.chunk(2, -1)[rank])
            ref = torch.nn.functional.linear(mixh_operand(x).chunk(2, -1)[rank], weight.chunk(2, -1)[rank])
            torch.testing.assert_close(local, ref, rtol=0, atol=0)
            moe = FusedMoE(2, 1, 96, 96, params_dtype=torch.bfloat16, quant_config=config, prefix=EXPERTS)
            assert isinstance(moe.quant_method, TargetExperts)
            assert moe.quant_method.config is config
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


class TestMixHRuntime(unittest.TestCase):
    def test_config_and_aligned_activation(self):
        registered = get_quantization_config("paper_mixh")
        self.assertIs(registered, MixHConfig)
        x = torch.arange(384).view(3, 128).remainder(29).bfloat16()
        with TemporaryDirectory() as folder, source(Path(folder)) as ck:
            ck.verify_headers()
            for method, stats, eta in (("mixh", None, None), ("mixh_gptq", "xr", None),
                                       ("mixh_unpair_gptq", "a", 0.01)):
                spec = make_config(ck, method, stats, eta)
                config = registered.from_config(spec)
                self.assertEqual(config.method, method)
                self.assertEqual(config.kind(NAME), "target")
                self.assertIsNone(config.kind("model.layers.0.mlp.gate"))
                chunks = [config.activation(t, sharded=True) for t in x.chunk(2, -1)]
                self.assertTrue(torch.equal(torch.cat(chunks, -1), mixh_operand(x)))
                with self.assertRaises(ValueError):
                    config.activation(x, divisor=torch.ones(128))
                for change in ({"rotation": "R32"}, {"nvfp4": [NAME + ".other"]}, {"target": "hif4"}):
                    with self.assertRaises(ValueError):
                        registered.from_config({**spec, **change})

    def test_split_group(self):
        with TemporaryDirectory() as folder:
            with source(Path(folder)) as ck:
                spec = make_config(ck, "mixh", None, None)
            torch.multiprocessing.spawn(check_shard, args=((Path(folder) / "store").as_uri(), spec), nprocs=2)


if __name__ == "__main__":
    unittest.main()
