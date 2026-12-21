"""Regression checks for sequence-paired, energy-weighted projection comparisons."""
import json
import unittest

import numpy as np

from .joint_metrics import aggregate, paired


class TestJointMetrics(unittest.TestCase):
    def test_energy_pooling_and_seed_mean(self):
        rows = []
        for layer, scale in [(7, 9), (0, 1)]:
            for seed, strength in [(12, 3), (11, 1)]:
                reference = scale * np.array([[10, 1, 1], [20, 2, 2]])
                sse = strength * np.array([[1, 1, 0], [0, 0, 2]])
                rows.append(dict(layer=layer, seed=seed, energy=reference, sse=sse,
                                 fp32_energy=2 * reference, continuous_sse=sse / 2, gptq_sse=sse,
                                 activation_sse=[1, 2], activation_energy=[90, 10],
                                 search_seconds=strength, fit_seconds=1., gptq_seconds=5.,
                                 reload_seconds=6., measure_seconds=7.))
        scores = aggregate(rows)
        json.dumps(scores, allow_nan=False)
        self.assertAlmostEqual(scores["nmse"], 100 * 16 / 360)
        self.assertAlmostEqual(scores["layers"]["0"], 100 * 8 / 36)
        self.assertAlmostEqual(scores["layers"]["7"], 100 * 8 / 324)
        self.assertEqual(scores["seeds"], [11, 12])
        np.testing.assert_allclose(scores["seed_nmse"], [100 * 8 / 360, 100 * 24 / 360])
        np.testing.assert_allclose(scores["qkv"], [100 * 4 / 300, 100 * 4 / 30, 100 * 8 / 30])
        self.assertAlmostEqual(scores["continuous"], scores["nmse"] / 4)
        self.assertAlmostEqual(scores["gptq"], scores["nmse"] / 2)
        self.assertEqual(scores["activation"], 3.)
        self.assertEqual(scores["seconds"], 8.)

    def test_resample_text_once_across_layers_projections_and_seeds(self):
        # Per-text changes cancel exactly only after averaging seeds, pooling
        # layers, and pairing Q with V of the same text across the two arms.
        rows, baseline = [], []
        for layer in (0, 7):
            energy = [[20, 90, 30], [80, 10, 50]]
            baseline.append(dict(layer=layer, seed=None, energy=energy, sse=[[4] * 3] * 2))
            for seed, noise in [(11, -1), (12, 1)]:
                sse = np.full((2, 3), 4)
                sse[:, 1] += noise
                if layer == 0:
                    sse[:, 0] += [2, -1]
                else:
                    sse[:, 2] -= [2, -1]
                rows.append(dict(layer=layer, seed=seed, energy=energy, sse=sse))
        result = paired(rows[::-1], baseline)
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["sequences"], 2)
        self.assertEqual([result[k] for k in ("delta", "low", "high")], [0., 0., 0.])

    def test_paired_ratios(self):
        row = dict(layer=0, seed=None, energy=[[1, 2, 1], [4, 8, 4]], sse=[[1, 0, 0], [2, 0, 0]])
        other = dict(row, sse=[[0, 0, 0], [4, 0, 0]])
        result = paired([row], [other])
        # The two extremes correspond to drawing text 0 or text 1 twice.
        self.assertEqual((result["delta"], result["low"], result["high"]), (-5., -12.5, 25.))
        self.assertEqual(result, paired([row], [other]))

    def test_input_contract(self):
        row = dict(layer=0, seed=0, sse=[[0, 1, 2]], energy=[[1, 2, 3]])
        for rows in ([], [row, row], [row, dict(row, seed=1, layer=1)],
                     [row, dict(row, seed=1, energy=[[2, 1, 3]])],
                     [dict(row, sse=[[1, 2]])], [dict(row, sse=[[0, 1, float("nan")]])],
                     [dict(row, energy=[[1, 0, 3]])]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                aggregate(rows)
        for other in (dict(row, layer=1), dict(row, energy=[[1, 3, 2]])):
            with self.assertRaises(ValueError):
                paired([row], [other])


if __name__ == "__main__":
    unittest.main()
