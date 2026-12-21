"""Search trajectories on a restricted MXFP4 block and exact discrete losses."""
from itertools import combinations, product
import json
import unittest

import torch

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from ..qwen3_mxfp4.fht32 import fht32_matrix
from .joint_rotation import score_rotations
from .joint_search import select_rotation
from .walsh import online_operand


class TestJointSearch(unittest.TestCase):
    def test_three_open_signs(self):
        x = torch.randn(97, 32, generator=torch.Generator().manual_seed(2)).bfloat16()
        s = qdq_native_nvfp4(x, torch.tensor(512.))
        h = fht32_matrix().double()

        def augmented(mask):
            signs = torch.tensor(mask + (1,) * 29)
            a = online_operand(x * signs, "mxfp4").double()
            r = signs[:, None] * h
            lam = .01 * a.square().sum()/32
            lhs = torch.cat((a, lam.sqrt() * torch.eye(32, dtype=torch.double)))
            rhs = torch.cat((s.double(), lam.sqrt() * r.T))
            m = torch.linalg.lstsq(lhs, rhs).solution
            return float((lhs @ m - rhs).square().sum())

        def score(masks):
            full = torch.tensor([m + (1,) * 29 for m in masks], dtype=torch.int8)
            return [r["score"] for r in score_rotations([(x, s)], "mxfp4", "walsh", full, .01)]

        table = {mask: augmented(mask) for mask in product((1, -1), repeat=3)}
        for value, expected in zip(score(list(table)), table.values(), strict=True):
            self.assertAlmostEqual(value, expected, places=9)
        result = select_rotation(score, 3, "single", 12)
        # The best local path for these operands ends above the global minimum.
        self.assertEqual(result["stop"], "no_improving_single")
        self.assertGreater(result["score"], min(table.values()))
        self.assertEqual(result["accepted_steps"], 2)
        current = (1, 1, 1)
        for group, point in zip(result["rounds"], result["checkpoints"][1:], strict=True):
            neighbors = [m for m in table if sum(a != b for a, b in zip(m, current)) == 1]
            best = min([current] + neighbors, key=table.get)
            self.assertEqual(group["start"], list(current))
            self.assertEqual(point["signs"], list(best))
            self.assertAlmostEqual(point["score"], table[best], places=9)
            current = best

    def test_double_after_stall(self):
        # Bits 2 and 5 must change together. The two most expensive singles
        # must stay out of the four-channel extension.
        def score(masks):
            return [(s[2]-s[5])**2 + (s[2]+1) + (s[5]+1)
                    + 8*(2-s[0]-s[1]) + 2*(2-s[3]-s[4]) for s in masks]

        single = select_rotation(score, 6, "single", 24)
        self.assertEqual(single["count"], 6)
        self.assertEqual(single["stop"], "no_improving_single")
        double = select_rotation(score, 6, "double", 24)
        self.assertEqual(double["rounds"][:1], single["rounds"])
        self.assertEqual([p["count"] for p in double["checkpoints"]], [0, 6, 12, 18, 24])
        self.assertEqual(double["rounds"][1]["flips"], list(map(list, combinations(range(2, 6), 2))))
        self.assertEqual(double["rounds"][1]["accepted"], [2, 5])
        self.assertEqual(double["rounds"][2]["kind"], "single")
        self.assertEqual(double["stop"], "no_improving_double")
        self.assertEqual(double["accepted_steps"], 1)
        self.assertEqual(double["score"], 0.)
        self.assertEqual(select_rotation(score, 6, "double", 11)["count"], 6)
        self.assertEqual(select_rotation(score, 6, "double", 12)["stop"], "budget")

    def test_random_prefixes(self):
        def score(masks):
            return [sum(i+1 for i, s in enumerate(m) if s > 0) for m in masks]

        for g in (32, 64):
            full = select_rotation(score, g, "random", 4*g, 20261220)
            short = select_rotation(score, g, "random", g, 20261220)
            first = full["rounds"][0]["masks"][:g]
            self.assertEqual(first, short["rounds"][0]["masks"])
            self.assertEqual(full["unique_count"], 4*g)
            self.assertEqual(full["checkpoints"][g]["signs"], short["signs"])
            self.assertEqual(json.loads(json.dumps(full)), full)
            scores = full["rounds"][0]["scores"]
            for i, point in enumerate(full["checkpoints"][1:], 1):
                self.assertEqual(point["score"], min(scores[:i]))
                self.assertEqual(point["count"], i)

    def test_budget_and_ties(self):
        def energy(masks):
            return [sum((s+1)**2 for s in m) for m in masks]

        for budget in (0, 3, 4, 7, 8):
            result = select_rotation(energy, 4, "single", budget)
            n = budget // 4
            self.assertEqual(result["count"], 4*n)
            self.assertEqual(result["stop"], "budget")
            self.assertEqual(result["signs"], [-1]*n + [1]*(4-n))
        tiny = select_rotation(lambda masks: [v*1e-11 for v in energy(masks)], 4, "single", 4)
        self.assertEqual(tiny["signs"], [1]*4)
        self.assertEqual(tiny["stop"], "no_improving_single")

    def test_invalid_inputs(self):
        for settings in ((0, "single", 1), (4, "single", -1), (2, "double", 6),
                         (3, "random", 8, 42), (3, "random", 1), (3, "other", 1)):
            with self.subTest(args=settings), self.assertRaises(ValueError):
                select_rotation(lambda masks: [m.count(1) for m in masks], *settings)
        for invalid in ([], [float("nan")], [float("inf")], [-1.]):
            with self.subTest(values=invalid), self.assertRaises(ValueError):
                select_rotation(lambda masks: invalid, 32, "single", 32)


if __name__ == "__main__":
    unittest.main()
