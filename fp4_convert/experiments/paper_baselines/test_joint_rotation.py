"""Check deployed operands, both elimination identities and independent augmented solves."""
import unittest

import torch

from .joint_rotation import activation, rotation_matrix, score_rotations
from .unpair import rotation
from .walsh import online_operand
from ..fixed_rotations import mixh_operand
from .regh import regh_operand


class TestRotationScore(unittest.TestCase):
    def test_operators(self):
        torch.manual_seed(42)
        for target, g in (("hif4", 64), ("mxfp4", 32)):
            x = torch.randn(179, 3*g).bfloat16()
            x[:, :g] = 0
            s = torch.randn_like(x)
            masks = torch.ones(3, g, dtype=torch.int8)
            masks[1, 3] = -1
            masks[2, [2, 5]] = -1
            fixed = regh_operand if g == 64 else mixh_operand
            self.assertTrue(torch.equal(fixed(x), activation(x, target, "fixed", masks[0])))
            self.assertTrue(torch.equal(rotation(target, x.device), rotation_matrix(target, "fixed", masks[0])))
            for basis, active in (("walsh", masks), ("fixed", masks[:1])):
                results = score_rotations([(x,s)], target, basis, active, .01)
                sliced = score_rotations(list(zip(x.split([7,25,114,33]), s.split([7,25,114,33]))),
                                         target, basis, active, .01, batch_size=2, rows=63)
                for signs, rec, parts in zip(active, results, sliced):
                    self.assertAlmostEqual(rec["score"], parts["score"], delta=1e-9)
                    a = activation(x, target, basis, signs)
                    if basis == "walsh":
                        expected = online_operand(x * signs.repeat(3), target)
                        self.assertTrue(torch.equal(a, expected))
                    r = rotation_matrix(target, basis, signs).double()
                    for ai, si, loss in zip(a.double().split(g, 1), s.double().split(g, 1), rec["blocks"]):
                        lam = .01 * ai.square().sum()/g
                        if not lam:
                            self.assertEqual(loss, si.square().sum())
                            continue
                        eye = torch.eye(g, dtype=torch.float64)
                        m = torch.linalg.lstsq(torch.cat((ai, lam.sqrt()*eye)),
                                               torch.cat((si, lam.sqrt()*r.T))).solution
                        direct = (ai @ m - si).square().sum() + lam * (m-r.T).square().sum()
                        l = torch.linalg.cholesky(ai.T @ ai + lam * eye)
                        z = torch.linalg.solve_triangular(l, ai.T @ si + lam*r.T, upper=False)
                        other = si.square().sum() + lam*r.square().sum() - z.square().sum()
                        self.assertAlmostEqual(loss, direct.item(), delta=1e-9)
                        self.assertAlmostEqual(loss, other.item(), delta=1e-9)
                        self.assertLessEqual(loss, (si-ai @ r.T).square().sum())
                self.assertEqual(min(range(len(results)), key=lambda i: results[i]["score"]),
                                 min(range(len(sliced)), key=lambda i: sliced[i]["score"]))

    def test_coverage_and_eta(self):
        masks = torch.ones(1,32,dtype=torch.int8)
        x = torch.ones(7,32)
        s = torch.zeros_like(x)
        def score(a, eta, signs=masks):
            return score_rotations([(a,s)], "mxfp4", "walsh", signs, eta)[0]["score"]
        self.assertLess(score(x, .001), score(x, .1))
        for a, eta, signs in ((s,.01,masks), (x,0,masks), (x,.01,masks*0),
                              (x[:,:31],.01,masks), (x*float("nan"),.01,masks)):
            with self.assertRaises((ValueError, ArithmeticError)):
                score(a, eta, signs)
