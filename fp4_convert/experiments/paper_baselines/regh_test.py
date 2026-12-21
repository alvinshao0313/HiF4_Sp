"""CPU regression tests for RegH UnPair export and split-G64 vLLM inference."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization import get_quantization_config

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from . import entry  # Register paper_regh in each spawned worker.
from .calibration import gptq
from .checkpoint import Checkpoint
from .layers import Projection
from .mixh_convert import convert
from .mixh_fit import fit_group, native_multipliers
from .regh import METHOD, QUANT_METHOD, regh_operand
from .runtime import TargetExperts, TargetLinear
from .test_mixh_convert import source
from .unpair import rotation, target_activation

NAME = "model.layers.0.self_attn.o_proj"
EXPERTS = "model.layers.0.mlp.experts"


def check_shard(rank, store, spec):
    import vllm.platforms
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (destroy_distributed_environment, destroy_model_parallel,
                                  init_distributed_environment, initialize_model_parallel)
    from vllm.platforms.cpu import CpuPlatform

    vllm.platforms.current_platform = CpuPlatform()
    config = get_quantization_config(QUANT_METHOD).from_config(spec)
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(world_size=2, rank=rank, local_rank=rank, backend="gloo",
                                     distributed_init_method=store)
        try:
            initialize_model_parallel(2, backend="gloo")
            # The centre G64 crosses the TP boundary at both Nemotron down widths.
            for width in (15680, 1856):
                x = torch.arange(3 * width).view(3, width).remainder(31).bfloat16()
                w = regh_operand(torch.arange(8 * width).view(8, width).remainder(17).float())
                shard = x.chunk(2, -1)[rank]
                a = regh_operand(x).chunk(2, -1)[rank]
                layer = RowParallelLinear(width, 8, bias=False, quant_config=config, prefix=NAME,
                                          params_dtype=torch.bfloat16, reduce_results=False, return_bias=False)
                assert isinstance(layer.quant_method, TargetLinear)
                layer.weight.weight_loader(layer.weight, w)
                layer.quant_method.process_weights_after_loading(layer)
                ref = torch.nn.functional.linear(a, w.chunk(2, -1)[rank])
                torch.testing.assert_close(layer(shard), ref, rtol=0, atol=0)
                if width == 1856:
                    moe = FusedMoE(2, 1, 2688, width, params_dtype=torch.bfloat16,
                                   quant_config=config, prefix=EXPERTS)
                    assert isinstance(moe.quant_method, TargetExperts)
                    local = moe.quant_method.config.activation(shard, sharded=True)
                    torch.testing.assert_close(local, a, rtol=0, atol=0)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


class TestRegH(unittest.TestCase):
    def test_fit(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "nv"
            source(folder)
            with Checkpoint(folder) as ck:
                node = Projection(ck, NAME, "cpu")
                multipliers = native_multipliers(node, ck)
                gen = torch.Generator().manual_seed(43)
                xs = [torch.randn(n, 64, generator=gen).bfloat16() for n in (111, 120)]
                r = rotation("hif4", "cpu")
                a = [target_activation(x, r, "hif4").float() for x in xs]
                s = torch.cat([qdq_native_nvfp4(x, multipliers[NAME]) for x in xs]).double()
                # Solve directly for M with prior R.T, independently of the delta implementation.
                z = torch.cat(a).double()
                gram = z.T @ z
                lam = .01 * gram.diag().mean()
                m = torch.linalg.solve(gram + lam * torch.eye(64).double(), z.T @ s + lam * r.double().T)
                expected = gptq(node.weight.float() @ m.float().T, a, "hif4").weights[0]
                report = fit_group([node], xs, "hif4", METHOD, stats="a", eta=.01, multipliers=multipliers)
                self.assertAlmostEqual(report["hessian_trace"] / gram.trace().item(), 1., places=5)
                self.assertTrue(torch.equal(node.weight, expected))
                self.assertTrue(torch.equal(node(xs[0]), torch.nn.functional.linear(a[0].bfloat16(), expected)))

    def test_export_and_split_group(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source(root / "nv")
            output = root / "regh"
            convert(root / "nv", output, METHOD, smoke_text="a b a b")
            spec = json.loads((output / "config.json").read_text())["quantization_config"]
            info = json.loads((output / "conversion.json").read_text())
            self.assertEqual((info["stats"], info["eta"], info["gptq_input"]), ("a", .01, "Q_HiF4(XR)"))
            self.assertEqual(set(spec["nvfp4"]), {n for rec in info["groups"] for n in rec["names"]})
            self.assertEqual(info["converted_projections"], 10)
            for record in info["groups"]:
                self.assertEqual(record["tokens"], 4)
                if record["names"][0].endswith("down_proj"):
                    self.assertEqual(record["nvfp4_multiplier"], 4.)
            registered = get_quantization_config(QUANT_METHOD)
            for change in ({"stats": "xr"}, {"group_size": 32}, {"target": "mxfp4"}, {"nvfp4": [NAME]}):
                with self.assertRaises(ValueError):
                    registered.from_config({**spec, **change})
            torch.multiprocessing.spawn(check_shard, args=((root / "store").as_uri(), spec), nprocs=2)


if __name__ == "__main__":
    unittest.main()
