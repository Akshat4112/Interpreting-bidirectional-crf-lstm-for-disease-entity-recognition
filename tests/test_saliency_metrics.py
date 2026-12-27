import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from explainers.saliency_metrics import (
    aggregate, feature_agreement_at_k, pairwise_table, rank_correlation,
    signed_rank_agreement_at_k,
)


class SaliencyMetricsTests(unittest.TestCase):
    def test_constant_and_short_correlations_are_undefined(self):
        for a,b in [([0,0,0],[0,0,0]), ([1,1,1],[1,2,3]), ([],[]), ([1],[2])]:
            self.assertTrue(math.isnan(rank_correlation(a,b)))

    def test_tied_spearman_uses_average_ranks(self):
        self.assertAlmostEqual(rank_correlation([1,1,2], [1,2,3]), math.sqrt(3)/2)
        self.assertAlmostEqual(rank_correlation([1,2,3], [3,2,1]), -1)

    def test_degenerate_vectors_never_become_successful_rows(self):
        rows = pairwise_table({'failed_lime':[0,0,0], 'attention':[1,2,3]})
        self.assertTrue(rows)
        self.assertTrue(all(not row['valid'] for row in rows))
        self.assertEqual(aggregate(rows), {})

    def test_invalid_inputs(self):
        for a,b in [([1],[1,2]), ([float('nan')],[1]), ([1],[float('inf')])]:
            with self.assertRaises(ValueError):
                rank_correlation(a,b)
        for k in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                feature_agreement_at_k([1,2],[2,1],k)

    def test_topk_ties_are_stable_and_signed_rank_requires_rank(self):
        self.assertEqual(feature_agreement_at_k([2,2,1],[2,1,2],1),1)
        self.assertEqual(signed_rank_agreement_at_k([3,2,1],[2,3,1],2),0)
        self.assertEqual(signed_rank_agreement_at_k([1,0],[-1,-2],1),0)

    def test_k_iterator_is_reused_for_all_pairs(self):
        rows = pairwise_table({'a':[1,2,3],'b':[2,3,1],'c':[3,1,2]},
                              k_values=iter([1,2]))
        self.assertEqual(len(rows), 3 * (2+3*2))


if __name__ == '__main__':
    unittest.main()
