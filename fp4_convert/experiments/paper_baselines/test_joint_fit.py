"""CPU contracts for the shared QKV solve, export and validation metrics."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from .checkpoint import Checkpoint
from .joint_fit import _reload, fit_selected
from .layers import Projection
from .mixh_fit import fit_group, native_multipliers
from .test_mixh_convert import source
from .walsh import online_operand


class TestJointFit(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.names = [f"model.layers.0.self_attn.{p}_proj" for p in "qkv"]
        self.gen = torch.Generator().manual_seed(123)

    def samples(self, width, inv):
        xs = [torch.randn(n, width, generator=self.gen).bfloat16() for n in (45, 69, 17, 21)]
        pairs = [(x, qdq_native_nvfp4(x, inv)) for x in xs]
        return pairs[:2], pairs[2:]

    def test_fixed_matches_conversion(self):
        source(self.root / "model")
        with Checkpoint(self.root / "model") as ck:
            for target, g, method in (("hif4", 64, "regh_unpair_gptq"), ("mxfp4", 32, "mixh_unpair_gptq")):
                nodes = [Projection(ck, n, "cpu") for n in self.names]
                inv = {n.name: native_multipliers(n, ck)[n.name] for n in nodes}
                train, val = self.samples(64, inv[self.names[0]])
                path = self.root / f"{target}.safetensors"
                result = fit_selected(train, val, [n.weight for n in nodes], target, "fixed",
                                      torch.ones(g, dtype=torch.int8), .01, path, self.names)
                reference = fit_group(nodes, [x for x, _ in train], target, method, stats="a", eta=.01, multipliers=inv)
                self.assertEqual(reference["hessian_trace"], result["hessian_trace"])
                self.assertEqual(reference["delta_norm"], result["delta_norm"])
                saved = load_file(path)
                for node in nodes:
                    self.assertTrue(torch.equal(saved[node.name + ".weight"], node.weight))
                with safe_open(path, framework="pt") as archive:
                    meta = archive.metadata()
                self.assertEqual(json.loads(meta["projections"]), self.names)
                with self.assertRaisesRegex(ValueError, "mapping"):
                    _reload(path, dict(meta, basis="walsh"), saved)
                with self.assertRaisesRegex(ValueError, "signs"):
                    _reload(path, meta, dict(saved, signs=-saved["signs"]))

    def test_signed_rotation_and_sequence_errors(self):
        for target, g in (("hif4", 64), ("mxfp4", 32)):
            train, val = self.samples(2 * g, torch.tensor(8.))
            weights = [torch.randn(n, 2 * g, generator=self.gen).bfloat16() for n in (16, 8, 8)]
            signs = torch.ones(g, dtype=torch.int8)
            signs[[1, 3]] = -1
            path = self.root / f"{target}.safetensors"
            result = fit_selected(train, val, weights, target, "walsh", signs, .03, path, self.names)
            json.dumps(result, allow_nan=False)
            saved = load_file(path)
            self.assertTrue(torch.equal(saved["signs"], signs))

            def transform(x):
                return online_operand(x * signs.repeat(2), target)
            a = torch.cat([transform(x) for x, _ in train]).double()
            s = torch.cat([s for _, s in train]).double()
            r = saved["rotation"].double()
            for i, (ab, sb) in enumerate(zip(a.chunk(2, 1), s.chunk(2, 1))):
                reg = torch.eye(g, dtype=torch.double) * (.03 * ab.square().sum() / g).sqrt()
                ref = torch.linalg.lstsq(torch.cat([ab, reg]), torch.cat([sb, reg @ r.T])).solution
                torch.testing.assert_close(saved["unpair_matrix"][i].double(), ref, rtol=1e-5, atol=2e-6)
            for j, (x, s) in enumerate(val):
                a = transform(x)
                for i, (n, w) in enumerate(zip(self.names, weights)):
                    q = saved[n + ".weight"]
                    self.assertEqual(saved[n + ".scale"].shape, (len(q), 2 * g // (4 if g == 64 else 32)))
                    y = (s @ w.T).float()
                    diff = (a @ q.T).float() - y
                    self.assertEqual(result["sse"][j][i], diff.square().double().sum().item())
                    self.assertEqual(result["energy"][j][i], y.square().double().sum().item())
            with self.assertRaises(FileExistsError):
                fit_selected(train, val, weights, target, "walsh", signs, .03, path, self.names)

    def test_no_coverage(self):
        zeros = torch.zeros(5, 64, dtype=torch.bfloat16)
        weights = [zeros] * 3
        with self.assertRaisesRegex(ValueError, "statistics"):
            fit_selected([(zeros, zeros)], [(zeros, zeros)], weights, "hif4", "walsh",
                         torch.ones(64, dtype=torch.int8), .01, self.root / "empty", self.names)


if __name__ == "__main__":
    unittest.main()
