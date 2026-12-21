"""Independent checks of PTQ ordering, asymmetric calibration and checkpoint consumption."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import load_file
from vllm.model_executor.layers.quantization import get_quantization_config

from ..e2e_diag_reconstruction.core.moe_semantic_hif4 import qdq_native_nvfp4
from ..qwen3_mxfp4.fht32 import apply_fht32, fht32_matrix
from ..qwen3_mxfp4.format import VALUES
from .calibration import gptq
from .checkpoint import Checkpoint
from .fit import calibrate_block
from .layers import Projection, TextBlocks
from .mixh_fit import native_multipliers
from .operands import operand
from .runtime import TargetLinear
from .test_mixh_convert import source
from .unpair_ptq import DIVISORS, METHODS, QUANT_METHOD, TRANSFORMS, convert, settings
from .unpair_ptq_entry import UnPairPTQConfig
from .unpair_ptq_fit import NativeReference, fit_group, fit_layer
from .unpair_quant import factors, mr_scales, quantize_columns, reference_error


def nearest(w, scale):
    # These continuous random test cases do not hit E2M1 midpoints.
    levels = w.new_tensor(VALUES)
    codes = (w.abs()[:, None] / scale[:, None] - levels).abs().argmin(1)
    return levels[codes].copysign(w) * scale


class QuantizationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def test_mr_static_order(self):
        x = torch.randn(256, 160) * torch.rand(160)
        h = x.T @ x
        w = torch.randn(7, 160) * torch.tensor([1., 8., .1, .5, 2.]).repeat_interleave(32)
        actual, scales = quantize_columns(w, *factors(h))
        self.assertTrue(torch.equal(scales, mr_scales(w)))
        # Independent sequential update. The original groups are different
        # sizes in magnitude and interleaved by the curvature ordering.
        order = h.diag().argsort(descending=True)
        self.assertGreater((order[:32] // 32).unique().numel(), 1)
        inv = torch.linalg.inv(h + .01 * h.diag().mean() * torch.eye(160))
        u = torch.linalg.cholesky(inv[order][:, order], upper=True)
        work = w[:, order].clone()
        expected = torch.empty_like(w)
        for j, k in enumerate(order):
            q = nearest(work[:, j], scales[:, k // 32])
            expected[:, k] = q
            work[:, j:] -= ((work[:, j] - q) / u[j, j])[:, None] * u[j, j:]
        torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
        self.assertTrue(torch.equal(mr_scales(torch.zeros(2, 32)), torch.ones(2, 1)))
        self.assertTrue(torch.frexp(scales * .75).mantissa.eq(.5).all())

    def test_mr_observer_before_e8m0(self):
        groups = torch.randn(24, 32)
        groups[:, 0] = 4.01
        # Exhaustive nearest-level lookup independent of the bucketized search.
        candidates = (groups.abs().amax(1)[:, None] / 6) * (1 - torch.arange(100) * .008)
        distances = (groups.abs()[:, None, :, None] -
                     candidates[:, :, None, None] * torch.tensor(VALUES)).abs()
        losses = distances.amin(3).pow(2.4).sum(2)
        chosen = candidates[torch.arange(len(groups)), losses.argmin(1)]
        expected = 2 ** ((6 * chosen).log2().floor() - 2) * (4 / 3)
        self.assertTrue((expected < 4 / 3).any())
        self.assertTrue(torch.equal(mr_scales(groups).flatten(), expected))

    def test_native_basis_and_gptaq(self):
        a = torch.randn(400, 160)
        s = torch.randn_like(a)
        m = fht32_matrix().expand(5, -1, -1) + .02 * torch.randn(5, 32, 32)
        big = torch.block_diag(*m.double())
        w = torch.randn(8, 160)
        fused = (w.double() @ big.T).float()
        z = s.double() @ torch.linalg.inv(big)
        torch.testing.assert_close(z @ fused.double().T, s.double() @ w.double().T, atol=3e-6, rtol=1e-5)
        h = a.T @ a
        residual = reference_error(s.T @ a, h, m)
        torch.testing.assert_close(residual.double(), (z - a.double()).T @ a.double(), atol=3e-4, rtol=1e-5)
        upper, dead, order, p = factors(h, residual)
        actual, scales = quantize_columns(fused, upper, dead, order, p)
        # Explicit asymmetric recurrence for a full block and a trailing group.
        correction = .25 * torch.triu(residual @ upper.T, 1) @ upper
        expected, work = torch.empty_like(fused), fused.clone()
        for start in (0, 128):
            end = min(start + 128, 160)
            errors = []
            for col in range(start, end):
                v = work[:, col].clone()
                q = nearest(v, scales[:, col // 32])
                expected[:, col] = q
                error = (v - q) / upper[col, col]
                errors.append(error)
                work[:, col:end] += (torch.outer(v, correction[col, col:end])
                                      - torch.outer(error, upper[col, col:end]))
            work[:, end:] += (work[:, start:end] @ correction[start:end, end:]
                              - torch.stack(errors, 1) @ upper[start:end, end:])
        torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)
        # With no teacher residual, GPTAQ must reduce to ordinary GPTQ.
        zero, _ = quantize_columns(fused, *factors(h, torch.zeros_like(h)))
        self.assertFalse(torch.equal(actual, zero))
        self.assertTrue(torch.equal(zero, gptq(fused, list(a.chunk(2)), "mxfp4").weights[0]))
        with self.assertRaises(torch.linalg.LinAlgError):
            reference_error(s.T @ a, h, torch.zeros_like(m))

    def test_options(self):
        for args in (("mrgptq", "none", None), ("gptaq", "paired", .01), ("awq", "unpair", 0),
                     ("awq", "unpair", float("inf")), ("gptaq", "other", None)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                settings(*args)
        with self.assertRaises(ValueError):
            factors(torch.zeros(32, 32))
        with self.assertRaises(ValueError):
            mr_scales(torch.zeros(2, 33))


class ConversionTest(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.src = self.root / "source"
        source(self.src)
        torch.manual_seed(91)

    @torch.inference_mode()
    def test_no_rotation_awq_matches_single_method(self):
        with Checkpoint(self.src) as ck:
            blocks = TextBlocks(ck, "cpu")
            baseline, plugin = blocks.load(0), blocks.load(0)
            inputs = blocks.embed([torch.tensor([1, 1, 2, 1, 2]), torch.tensor([2, 2, 1])])
            hidden = list(inputs)
            expected = calibrate_block(baseline, inputs, lambda x: blocks.kwargs(0, x), "mxfp4", "awq")
            actual = fit_layer(plugin, blocks, 0, hidden, None, "awq", "none", None)
            self.assertEqual(actual, expected)
            for x, y in zip(inputs, hidden, strict=True):
                self.assertTrue(torch.equal(baseline(x, **blocks.kwargs(0, x)), y))
            for a, b in zip(baseline.modules(), plugin.modules(), strict=True):
                if isinstance(a, Projection):
                    self.assertTrue(torch.equal(a.weight, b.weight))
                    self.assertTrue(torch.equal(a.channel_scale, b.channel_scale))

    @torch.inference_mode()
    def test_awq_scaled_fit(self):
        with Checkpoint(self.src) as ck:
            name = "model.layers.0.self_attn.o_proj"
            node = Projection(ck, name, "cpu")
            # Give the two original G16 groups in each G32 different
            # exponents. Uniform source scales are already exact on MXFP4.
            node.weight.unflatten(1, (-1, 32))[:, :, :16].mul_(8)
            original = node.weight.detach().clone().double()
            inputs = torch.randn(300, 64).bfloat16()
            inputs.unflatten(1, (-1, 32))[:, :, 16:].mul_(8)
            scale = native_multipliers(node, ck)
            fit_group([node], list(inputs.split(150)), "mxfp4", "awq", transform="unpair",
                      eta=.01, scales=scale, teacher=None)
            divisor = node.channel_scale
            self.assertFalse(torch.equal(divisor, torch.ones_like(divisor)))
            a = operand(apply_fht32(inputs.float() / divisor), "mxfp4")
            s = qdq_native_nvfp4(inputs, scale[name])
            expected = []
            for aa, ss, d, w in zip(a.double().chunk(2, 1), s.double().chunk(2, 1),
                                     divisor.double().chunk(2), original.chunk(2, 1)):
                penalty = torch.eye(32).double() * (.01 * aa.square().sum() / 32).sqrt()
                lhs = torch.cat([aa, penalty])
                rhs = torch.cat([ss / d, penalty @ fht32_matrix().double().T])
                expected.append((w * d) @ torch.linalg.lstsq(lhs, rhs).solution.T)
            q = operand(torch.cat(expected, 1).float(), "mxfp4")
            self.assertTrue(torch.equal(node.weight, q))
            self.assertTrue(torch.equal(node(inputs), a @ q.T))

    @torch.inference_mode()
    def test_native_prefix(self):
        with Checkpoint(self.src) as ck:
            blocks = TextBlocks(ck, "cpu")
            layer = blocks.load(0)
            hidden = blocks.embed([torch.tensor([1, 2, 1, 1]), torch.tensor([2, 2])])
            initial = list(hidden)
            scales = native_multipliers(layer, ck)
            teacher = NativeReference(layer, hidden, lambda x: blocks.kwargs(0, x), "cpu", scales)
            name = "model.layers.0.self_attn.q_proj"
            for x, y, s in zip(initial, hidden, teacher.rows(name), strict=True):
                self.assertFalse(torch.equal(x, y))
                ref = qdq_native_nvfp4(layer.input_layernorm(x)[0], scales[name])
                self.assertTrue(torch.equal(s, ref))
            for idx in range(2):
                name = f"model.layers.0.mlp.experts.{idx}.down_proj"
                self.assertEqual([len(x) for x in teacher.rows(name)], [4, 2])

    def test_export_and_runtime(self):
        cls = get_quantization_config(QUANT_METHOD)
        self.assertIs(cls, UnPairPTQConfig)
        x = torch.randn(11, 64).bfloat16()
        name = "model.layers.0.self_attn.q_proj"
        for method in METHODS:
            results = {}
            for transform in TRANSFORMS:
                if method == "mrgptq" and transform == "none":
                    continue
                with self.subTest(method=method, transform=transform):
                    folder = self.root / f"{method}-{transform}"
                    convert(self.src, folder, method, transform=transform, smoke_text="a b a b " * 4)
                    info = json.loads((folder / "conversion.json").read_text())
                    self.assertEqual(info["converted_projections"], 10)
                    self.assertTrue(info["complete"] and info["qualification"])
                    self.assertTrue(all(("delta_norm" in group) == (transform == "unpair")
                                        for group in info["groups"]))
                    spec = json.loads((folder / "config.json").read_text())["quantization_config"]
                    config = cls.from_config(spec)
                    config.maybe_update_config(folder)
                    with self.assertRaises(ValueError):
                        cls.from_config(dict(spec, rotation="MixH"))
                    frozen = load_file(folder / "model-layer-000.safetensors")
                    results[transform] = frozen[name + ".weight"]
                    with Checkpoint(self.src) as ck:
                        node = Projection(ck, name, "cpu")
                    node.weight.data = results[transform]
                    linear = TargetLinear(config, name)
                    linear.process_weights_after_loading(node)
                    y = linear.apply(node, x)
                    scaled = x
                    if method == "awq":
                        divisors = load_file(folder / DIVISORS)
                        self.assertEqual(set(divisors), set(spec["nvfp4"]))
                        self.assertTrue(torch.equal(divisors[name], divisors[name.replace("q_proj", "k_proj")]))
                        scaled = x.float() / divisors[name]
                        with self.assertRaises(ValueError):
                            cls.from_config(dict(spec, divisors_sha256="invalid")).maybe_update_config(folder)
                    a = operand(scaled if transform == "none" else apply_fht32(scaled), "mxfp4")
                    self.assertTrue(torch.equal(y, a @ node.weight.T))
            self.assertFalse(torch.equal(results["paired"], results["unpair"]))


if __name__ == "__main__":
    unittest.main()
