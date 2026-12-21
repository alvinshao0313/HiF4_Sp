"""Contract tests for matched controls, supplement and native router tie handling."""
import unittest

import torch
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeConfig, Qwen3MoeTopKRouter

from .joint_prefix import _route
from .joint_scale import LAYERS, SEEDS, methods, passes, summarize


class TestScale(unittest.TestCase):
    def test_both_controls_need_majority_and_lower_error(self):
        win = dict(wins=2, layers=3, delta=-.001)
        for key in ("fixed@0.01", "walsh@0.01"):
            checks = {"walsh@0.01": win, "fixed@0.01": win}
            self.assertTrue(passes(checks))
            for loss in (dict(wins=1), dict(delta=0.), dict(delta=.001)):
                self.assertFalse(passes({**checks, key: dict(win, **loss)}))

    def test_supplement_cannot_rescue_primary_or_trigger_s1k(self):
        self.assertEqual(len(methods("hif4")), 3)
        for primary in (.9, 1.1):
            data = []
            for name in methods("mxfp4"):
                search = name.startswith("random")
                value = (primary if name.endswith("@0.01") else 2-primary) if search else 1.
                for layer in LAYERS:
                    for seed in (SEEDS if search else [None]):
                        data.append(dict(method=name, layer=layer, seed=seed,
                                         sse=[[value]*3]*8, energy=[[100.]*3]*8))
            result = summarize(data, "mxfp4")
            self.assertEqual(result["passed"], primary < 1)
            self.assertEqual(result["paired"]["fixed@0.001"]["delta"] < 0, primary > 1)

    def test_native_router_matches_reference_including_ties(self):
        cfg = Qwen3MoeConfig(hidden_size=32, num_experts=128, num_experts_per_tok=8, norm_topk_prob=True)
        gate = Qwen3MoeTopKRouter(cfg).bfloat16()
        x = torch.eye(32, dtype=torch.bfloat16)
        with torch.no_grad():
            gate.weight.copy_(torch.arange(128).view(-1, 1)//16)
            for actual, expected in zip(_route(gate.weight, x), gate(x), strict=True):
                self.assertTrue(torch.equal(actual, expected))
