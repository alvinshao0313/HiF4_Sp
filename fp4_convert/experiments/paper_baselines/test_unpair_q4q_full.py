"""Check full-width compensation against direct regression of the fused weights."""
import unittest

import torch

from .unpair import UnPair, fuse
from .unpair_q4q_full import accumulate_full, full_solution


class TestFullCompensation(unittest.TestCase):
    def test_full_and_direct_weight_solve(self):
        torch.manual_seed(42)
        for d in (64, 128):
            with self.subTest(width=d):
                stats = UnPair(d, "hif4", "cpu")
                a = torch.randn(512, d)
                s = a.roll(64, dims=1) + .1 * torch.randn_like(a)
                w = torch.randn(7, d)
                gram = torch.zeros(d, d)
                cross = torch.zeros_like(gram)
                for x, y in zip(a.split(256), s.split(256)):
                    accumulate_full(gram, cross, x, y, stats.r)
                    stats.add(x, y)
                m, info = full_solution(gram, cross, stats.r, .01)
                self.assertLess(info["relative_residual"], 1e-6)
                paired = torch.block_diag(*([stats.r.double().T] * (d // 64)))
                reg = torch.eye(d, dtype=torch.double) * (.01 * a.double().square().sum() / d).sqrt()
                lhs = torch.cat((a.double(), reg))
                rhs = torch.cat((s.double() @ w.double().T, reg @ paired @ w.double().T))
                expected = torch.linalg.lstsq(lhs, rhs).solution
                torch.testing.assert_close((w @ m.T).double(), expected.T, atol=5e-6, rtol=1e-5)
                if d == 64:
                    torch.testing.assert_close(w @ m.T, fuse(w, stats.solve(.01)))
                else:
                    self.assertGreater(m[:64, 64:].norm().item(), 0)


if __name__ == "__main__":
    unittest.main()
