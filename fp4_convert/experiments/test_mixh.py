"""MixH direction, G32 rounding and fused MXFP4 operand checks."""
import math
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from .fixed_rotations import apply_mixh, mixh_matrix, mixh_operand
from .qwen3_mxfp4.fht32 import fht32_matrix
from .qwen3_mxfp4.format import dequantize, quantize, unpack_codes
from .qwen3_mxfp4.test_format import scalar_reference
from .qwen3_mxfp4_r16x2.transform import apply_r16x2, r16x2_matrix


PAPER_MATRIX = Path(__file__).resolve().parents[2] / "ACL/experiments/r32_fixed/MixH.npy"


class MixHTests(unittest.TestCase):
    @unittest.skipUnless(PAPER_MATRIX.is_file(), "Paper checkout unavailable")
    def test_paper_matrix(self):
        self.assertTrue(torch.equal(mixh_matrix(), torch.from_numpy(np.load(PAPER_MATRIX)).float()))

    def test_direction_pairing_and_walsh_spectrum(self):
        r = mixh_matrix()
        self.assertTrue(torch.equal(apply_mixh(torch.eye(32)), r))
        self.assertFalse(torch.equal(r, r.T))
        changed = torch.where((r != r16x2_matrix()).any(1))[0].tolist()
        self.assertEqual(changed, [0, 1, 4, 21])
        torch.testing.assert_close(r.double() @ r.double().T, torch.eye(32, dtype=torch.float64),
                                   rtol=0, atol=1e-7)
        spectrum = apply_mixh(fht32_matrix()).abs().sort().values
        expected = torch.tensor([0.] * 4 + [.125] * 16 + [.25] * 12).expand(32, -1)
        torch.testing.assert_close(spectrum, expected, rtol=0, atol=1e-7)
        g = torch.Generator().manual_seed(1234)
        x, w = (torch.randn(n, 96, generator=g).bfloat16() for n in (3, 7))
        original = x.double() @ w.double().T
        torch.testing.assert_close(apply_mixh(x).double() @ apply_mixh(w).double().T, original,
                                   rtol=2e-6, atol=2e-6)
        wrong = (w.float().reshape(-1, 32) @ r.T).reshape_as(w)
        self.assertFalse(torch.allclose(apply_mixh(x).double() @ wrong.double().T, original))

    def test_block_layout_and_rounding(self):
        g = torch.Generator().manual_seed(17)
        for dtype in (torch.float32, torch.bfloat16):
            for shape in ((32,), (2, 3, 96), (2, 928), (1, 2048)):
                x = torch.randn(*shape, 2, generator=g, dtype=dtype)[..., 1]
                before = x.clone()
                rotated = apply_mixh(x)
                ref = (x.double().reshape(-1, 32) @ mixh_matrix().double()).reshape_as(x)
                torch.testing.assert_close(rotated, ref.float(), rtol=2e-6, atol=2e-6)
                codes, scales = scalar_reference(rotated)
                expected = dequantize(codes[..., ::2] | (codes[..., 1::2] << 4), scales)
                self.assertTrue(torch.equal(mixh_operand(x).view(torch.int16), expected.view(torch.int16)))
                self.assertTrue(torch.equal(x, before))

        # Premature BF16 rounding would take 7.99 to 8 and double the E8M0 scale.
        x = torch.zeros(96)
        x[0], x[32] = 7.99 * math.sqrt(32), 8.01 * math.sqrt(32)
        expected = torch.tensor([6., 8., 0.], dtype=torch.bfloat16).repeat_interleave(32)
        torch.testing.assert_close(mixh_operand(x).abs(), expected, rtol=0, atol=0)

    def test_empty_and_invalid(self):
        for fn, dtype in ((apply_mixh, torch.float32), (mixh_operand, torch.bfloat16)):
            empty = fn(torch.empty(2, 0, 96))
            self.assertEqual(empty.shape, (2, 0, 96))
            self.assertEqual(empty.dtype, dtype)
            for invalid in (torch.zeros(()), torch.zeros(2, 0), torch.zeros(33), torch.arange(32)):
                with self.assertRaises(ValueError):
                    fn(invalid)

    def test_fused_kernel(self):
        interpret = os.getenv("TRITON_INTERPRET") == "1"
        if not interpret and not torch.cuda.is_available():
            self.skipTest("Requires CUDA or TRITON_INTERPRET=1")
        from .qwen3_mxfp4_r16x2.kernels import activation_kernel

        for mixh, dtype in ((True, torch.bfloat16), (True, torch.float32), (False, torch.bfloat16)):
            x = torch.randn(4, 96, generator=torch.Generator().manual_seed(42), dtype=dtype)
            x[0].zero_()
            x[1].fill_(1)
            x[2, 32:64] *= 128
            ref = apply_mixh(x) if mixh else apply_r16x2(x)
            if not interpret:
                x = x.cuda()
            q = torch.empty_like(x, dtype=torch.bfloat16)
            rotated = torch.empty_like(x, dtype=torch.float32)
            codes = torch.empty_like(x, dtype=torch.uint8)
            scales = torch.empty((4, 3), device=x.device, dtype=torch.uint8)
            activation_kernel[(4, 3)](x, q, codes, scales, rotated, 96, True, MIXH=mixh,
                                       num_warps=1, enable_fp_fusion=False)
            torch.testing.assert_close(rotated.cpu(), ref, rtol=2e-6, atol=2e-6)
            packed, expected_scales = quantize(rotated.cpu())
            self.assertTrue(torch.equal(scales.cpu(), expected_scales))
            self.assertTrue(torch.equal(codes.cpu(), unpack_codes(packed)))
            expected = dequantize(packed, expected_scales)
            self.assertTrue(torch.equal(q.cpu().view(torch.int16), expected.view(torch.int16)))
            if x.is_cuda and mixh:
                self.assertTrue(torch.equal(mixh_operand(x), q))


if __name__ == "__main__":
    unittest.main()
