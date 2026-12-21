"""Standard H UnPair conversion vs the C3 fixed Walsh reference and sequential GPTQ."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import load_file

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from .checkpoint import Checkpoint
from .joint_fit import fit_selected
from .layers import Projection
from .mixh_convert import convert
from .mixh_fit import fit_group, native_multipliers
from .standard_h import METHODS, TARGETS, validate_config
from .test_mixh_convert import source
from .walsh import online_operand


class TestStandardH(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.src = self.root / "nv"
        source(self.src)

    def test_standard_matches_c3(self):
        names = [f"model.layers.0.self_attn.{p}_proj" for p in "qkv"]
        gen = torch.Generator().manual_seed(238)
        xs = [torch.randn(n, 64, generator=gen).bfloat16() for n in (53, 87, 17)]
        with Checkpoint(self.src) as ck:
            for method, g in zip(METHODS, (64, 32), strict=True):
                target = TARGETS[method]
                nodes = [Projection(ck, n, "cpu") for n in names]
                scales = {n.name: native_multipliers(n, ck)[n.name] for n in nodes}
                pairs = [(x, qdq_native_nvfp4(x, scales[names[0]])) for x in xs]
                file = self.root / f"{method}.safetensors"
                ref = fit_selected(pairs[:2], pairs[2:], [n.weight for n in nodes], target, "walsh",
                                   torch.ones(g, dtype=torch.int8), .01, file, names)
                report = fit_group(nodes, xs[:2], target, method, stats="a", eta=.01, multipliers=scales)
                for key in ("hessian_trace", "delta_norm"):
                    self.assertEqual(ref[key], report[key])
                tensors = load_file(file)
                for node in nodes:
                    w = tensors[node.name + ".weight"]
                    self.assertTrue(torch.equal(w, node.weight))
                    self.assertTrue(torch.equal(node(xs[2]), online_operand(xs[2], target) @ w.T))

    def test_roundtrip(self):
        for method in METHODS:
            with self.assertRaises(ValueError):
                convert(self.src, self.root / "bad", method, stats="xr", smoke_text="a b")
            out = self.root / method
            convert(self.src, out, method, smoke_text="a b a b")
            spec = json.loads((out / "config.json").read_text())["quantization_config"]
            validate_config(spec)
            info = json.loads((out / "conversion.json").read_text())
            self.assertEqual(info["converted_projections"], 10)
            self.assertEqual((spec["stats"], spec["eta"]), ("a", .01))
            self.assertEqual(spec["rotation"], "H64" if spec["target"] == "hif4" else "H32")
            self.assertEqual(set(spec["nvfp4"]), {n for g in info["groups"] for n in g["names"]})
            with self.assertRaises(ValueError):
                validate_config({**spec, "input_sign_flips": [0, 1, 4, 21]})

    @unittest.skipUnless(torch.cuda.device_count() == 2, "requires exactly two visible GPUs")
    def test_parallel_expert_weights(self):
        for method in METHODS:
            destinations = [self.root / f"{method}_{i}" for i in range(2)]
            for i, out in enumerate(destinations):
                convert(self.src, out, method, device="cuda", smoke_text="a b a b " * 32,
                        expert_parallel=bool(i))
            left, right = [load_file(out / "model-layer-000.safetensors") for out in destinations]
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assertTrue(torch.equal(left[key], right[key]), key)


if __name__ == "__main__":
    unittest.main()
