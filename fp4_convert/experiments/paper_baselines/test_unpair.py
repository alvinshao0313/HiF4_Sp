"""Numerical contracts for the shared transform and its GPTQ handoff."""
import unittest

import torch

from .calibration import gptq
from .unpair import UnPair, fuse, gptq_options


class TestUnPair(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_gptq_defaults_and_controls(self):
        self.assertEqual(gptq_options(unpair=False), ("xr", None))
        self.assertEqual(gptq_options(unpair=True), ("a", .01))
        self.assertEqual(gptq_options(unpair=False, stats="a"), ("a", None))
        self.assertEqual(gptq_options(unpair=True, stats="xr", eta=.03), ("xr", .03))
        for args in (dict(unpair=True, stats=""), dict(unpair=False, eta=.01),
                     dict(unpair=True, eta=0), dict(unpair=True, eta=float("nan"))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                gptq_options(**args)

    def test_shared_solution(self):
        for target, g in (("hif4", 64), ("mxfp4", 32)):
            with self.subTest(target=target):
                stats = UnPair(2*g, target, "cpu")
                r = stats.r.double()
                torch.testing.assert_close(r.T @ r, torch.eye(g, dtype=torch.double), atol=1e-7, rtol=0)
                if g == 32:
                    self.assertFalse(torch.equal(r, r.T))
                a = torch.randn(160, 2*g)
                s = torch.randn_like(a)
                w = torch.randn(7, 2*g)
                stats.add(a[:32], s[:32])
                stats.add(a[32:], s[32:])
                m = stats.solve(.03)
                result = fuse(w, m)
                # Independently solve for the output weights by augmented least squares.
                for i, (ab, sb, wb) in enumerate(zip(a.chunk(2, 1), s.chunk(2, 1), w.chunk(2, 1))):
                    ab, sb, wb = ab.double(), sb.double(), wb.double()
                    reg = torch.eye(g, dtype=torch.double) * (.03 * ab.square().sum()/g).sqrt()
                    lhs = torch.cat((ab, reg))
                    rhs = torch.cat((sb @ wb.T, reg @ r.T @ wb.T))
                    ref = torch.linalg.lstsq(lhs, rhs).solution
                    torch.testing.assert_close(result.chunk(2, 1)[i].double(), ref.T, atol=5e-6, rtol=1e-5)

    def test_zero_and_rank_deficient(self):
        stats = UnPair(64, "mxfp4", "cpu")
        paired = stats.r.T.expand(2, -1, -1)
        self.assertTrue(torch.equal(stats.solve(), paired))
        with self.assertRaises(ValueError):
            stats.gptq(torch.randn(2, 64))
        a = torch.zeros(5, 64)
        a[:, 32:] = 1
        stats.add(a, torch.randn_like(a))
        self.assertTrue(torch.equal(stats.solve()[0], paired[0]))
        self.assertTrue(torch.isfinite(stats.solve()).all())
        for eta in (0., -1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                stats.solve(eta)
        with self.assertRaises(ValueError):
            stats.add(a, a[:, :32])
        with self.assertRaises(ValueError):
            UnPair(96, "hif4", "cpu")

    def test_gptq_reuses_target_gram(self):
        for target in ("hif4", "mxfp4"):
            with self.subTest(target=target):
                stats = UnPair(128, target, "cpu")
                # Two sequences give GPTQ.add_batch the same normalization as the sum.
                a = [torch.randint(-3, 4, (n, 128)).float() for n in (72, 120)]
                for x in a:
                    stats.add(x, torch.randn_like(x))
                original = stats.gram.clone()
                w = fuse(torch.randn(16, 128), stats.solve())
                q, scales = stats.gptq(w)
                self.assertTrue(torch.equal(stats.gram, original))
                self.assertTrue(torch.equal(q, gptq(w, a, target).weights[0]))
                size = 4 if target == "hif4" else 32
                levels = torch.arange(8) / 4 if size == 4 else torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6])
                self.assertTrue(torch.isin(q.abs() / scales.repeat_interleave(size, 1), levels).all())


if __name__ == "__main__":
    unittest.main()
