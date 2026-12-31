"""Independent fixed-mask control receipt regression tests, no model/data."""
import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
from explainers.control_receipts import verify_control_receipt
from explainers.quality_controls import perturbation_controls


def fixture(coefficients=(.06, .02, .04, .01, -.02), attribution=(.09, -.02, .04, .01, .03), signed=True):
    return perturbation_controls(["fictional"]*len(attribution), list(attribution),
                                 lambda masks: .4 + np.asarray(masks) @ np.asarray(coefficients),
                                 signed=signed)


class ControlReceiptTests(unittest.TestCase):
    def test_exact_frozen_orders_and_tie_policy(self):
        attribution = [.2, -.2, .1, 0, -.01]
        report = fixture(attribution=attribution)
        scores = verify_control_receipt(report, attribution, signed=True, original=.51, baseline=.4)
        self.assertEqual(report["curves"]["magnitude"]["order"], [0,1,2,4,3])
        self.assertEqual(report["curves"]["signed_descending"]["order"], [0,2,3,4,1])
        self.assertEqual(scores[0], .4)
        self.assertAlmostEqual(scores[(1<<5)-1], .51)
        self.assertGreater(len(scores), 2)
        tied = fixture(attribution=[.2] * 5, signed=False)
        self.assertFalse(tied["ranking_informative"])
        self.assertFalse(tied["signed_ranking_informative"])
        verify_control_receipt(tied,[.2]*5,signed=False)

    def test_all_derived_fields_and_orders_are_validated(self):
        values = [.09, -.02, .04, .01, .03]
        report = fixture(attribution=values)
        mutations = (
            lambda r: r.update(ranking_informative=False),
            lambda r: r.update(signed_ranking_informative=False),
            lambda r: r["curves"]["magnitude"].update(score_delta=0),
            lambda r: r["curves"]["magnitude"].update(order=list(reversed(range(5)))),
            lambda r: r["curves"]["random"][0].update(order=r["curves"]["random"][1]["order"]),
            lambda r: r["curves"]["random_mean"]["top_k"]["3"].update(insertion_gain=123),
            lambda r: r["curves"]["advantage_over_random_mean"].update(deletion_auc=99),
            lambda r: r["curves"]["magnitude"]["top_k"]["5"].update(effective_k=True),
            lambda r: r["curves"]["magnitude"].pop("order"),
        )
        for mutate in mutations:
            bad = copy.deepcopy(report)
            mutate(bad)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                verify_control_receipt(bad, values, signed=True)

    def test_internally_consistent_curve_cannot_disagree_on_repeated_mask(self):
        # Positive attribution means signed and magnitude orders are identical.
        values = [.09, .02, .04, .01, .03]
        report = fixture(attribution=values)
        changed = copy.deepcopy(report)
        curve = changed["curves"]["signed_descending"]
        # Change only a non-endpoint, non-top-k step, then fully recompute its
        # AUC and gap so arithmetic-only validation would accept it.
        curve["deletion_curve"][1] += .04
        d = curve["deletion_curve"]
        curve["deletion_auc"] = math.fsum((a+b)/2 for a,b in zip(d,d[1:]))/5
        curve["gap"] = curve["insertion_auc"] - curve["deletion_auc"]
        with self.assertRaisesRegex(ValueError, "same fixed-target mask"):
            verify_control_receipt(changed, values, signed=True)

    def test_cross_method_shared_masks_even_after_separate_execution(self):
        values = [.09, -.02, .04, .01, .03]
        report = fixture(attribution=values)
        # Reorder coefficients, preserving full and zero-mask score. Both
        # receipts are independently self-consistent, but they disagree as
        # supposed runs of the SAME fixed-target probability function.
        other = fixture(coefficients=(-.02, .01, .04, .02, .06), attribution=values)
        shared = {}
        verify_control_receipt(report, values, signed=True, shared_scores=shared)
        saved = copy.deepcopy(shared)
        verify_control_receipt(report, values, signed=True, shared_scores=shared)
        self.assertEqual(saved, shared)
        verify_control_receipt(other, values, signed=True)
        with self.assertRaisesRegex(ValueError,"same fixed-target mask"):
            verify_control_receipt(other, values, signed=True, shared_scores=shared)
        self.assertEqual(saved, shared, "failed audit must not partially mutate shared identity")

    def test_invalid_unsigned_and_single_position_not_informative(self):
        report = fixture(coefficients=[.2], attribution=[.4], signed=False)
        verify_control_receipt(report,[.4],signed=False)
        self.assertFalse(report["ranking_informative"])
        with self.assertRaises(ValueError):
            verify_control_receipt(report,[-.4],signed=False)
