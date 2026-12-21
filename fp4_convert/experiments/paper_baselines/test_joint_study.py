"""Numerical selection rules, including late eta search and boundary extensions."""
import unittest

from .joint_study import (DEV, TRANSFER, STRATEGIES, TARGETS, choose_search, choose_eta,
                          comparisons, extension, transfer_passed)


def rows(value, seconds=1., layers=DEV):
    return [dict(layer=layer, seed=None, sse=[[value]*3]*8, energy=[[100.]*3]*8,
                 fit_seconds=1., gptq_seconds=2., search_seconds=seconds) for layer in layers]


def screen_data():
    return {target: {"walsh@0.01": rows(1.), "fixed@0.01": rows(.9),
                     **{arm+"@0.01": rows(1.1) for arm in STRATEGIES}} for target in TARGETS}


class TestJointStudy(unittest.TestCase):
    def test_unified_and_cost(self):
        data = screen_data()
        for target in TARGETS:
            data[target]["random4@0.01"] = rows(.8, 3.)
            data[target]["single1@0.01"] = rows(.8)
        data["hif4"]["double4@0.01"] = rows(.7)
        decisions = choose_search(data)
        self.assertTrue(all(d["chosen"] == "single1@0.01" for d in decisions.values()))
        self.assertTrue(all(d["initial_gain"] > 0 for d in decisions.values()))

    def test_separate_tuning(self):
        data = screen_data()
        data["hif4"]["single1@0.01"] = rows(.8)
        data["mxfp4"]["random4@0.01"] = rows(1.)
        decisions = choose_search(data)
        d = decisions["mxfp4"]
        self.assertLess(d["initial_gain"], 0)
        table = data["mxfp4"]
        for arm, errors in (("walsh", (.92,.93,.94)), ("fixed", (1.,.8,.85)), ("random4", (.9,.8,.7))):
            for eta, error in zip((.001,.03,.1), errors):
                table[f"{arm}@{eta}"] = rows(error)
        self.assertEqual(extension(table, d), [.0001, .3])
        choose_eta(data, decisions, ["mxfp4"])
        self.assertEqual((d["chosen"], d["walsh"], d["fixed"]),
                         ("random4@0.1", "walsh@0.001", "fixed@0.03"))
        self.assertTrue({"random4@0.01", "fixed@0.1", "walsh@0.1"} <= set(comparisons(d)))
        self.assertFalse(decisions["hif4"]["tuned"])

    def test_transfer_needs_both_controls_and_majority(self):
        decision = dict(chosen="single1@0.01", fixed="fixed@0.01", walsh="walsh@0.01")
        values = {name: rows(1., layers=TRANSFER) for name in decision.values()}
        candidate = rows(.8, layers=TRANSFER)
        values[decision["chosen"]][:10] = candidate[:10]
        self.assertFalse(transfer_passed(values, decision))
        values[decision["chosen"]][10] = candidate[10]
        self.assertTrue(transfer_passed(values, decision))
        values[decision["fixed"]] = rows(.7, layers=TRANSFER)
        self.assertFalse(transfer_passed(values, decision))
