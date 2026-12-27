import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from benchmark_report import aggregate,entity_metrics,verified_metrics_path,verify_splits


class BenchmarkReportTests(unittest.TestCase):
    def test_partial_seeds_never_get_a_successful_mean(self):
        report=aggregate([{'model':'bilstm','seed':41,'precision':.5,'recall':.6,'f1':.55}])
        row=next(r for r in report if r['model']=='bilstm')
        self.assertFalse(row['complete'])
        self.assertIsNone(row['f1_mean'])
        self.assertEqual(row['missing_seeds'],[42,43])

    def test_population_std_and_single_deterministic_baseline(self):
        rows=[{'model':'bilstm','seed':s,'precision':v,'recall':v,'f1':v}
              for s,v in zip((41,42,43),(.2,.4,.6))]
        rows.append({'model':'naive_bayes','seed':None,'precision':.3,'recall':.4,'f1':.35})
        summary={r['model']:r for r in aggregate(rows)}
        self.assertAlmostEqual(summary['bilstm']['f1_mean'],.4)
        self.assertAlmostEqual(summary['bilstm']['f1_std_population'],(0.08/3)**.5)
        self.assertEqual(summary['naive_bayes']['f1_std_population'],0)

    def test_duplicate_and_unknown_seeds_are_rejected(self):
        row={'model':'bilstm','seed':41,'precision':0,'recall':0,'f1':0}
        with self.assertRaises(ValueError):aggregate([row,row])
        with self.assertRaises(ValueError):aggregate([{**row,'seed':99}])
        with self.assertRaises(ValueError):aggregate([{**row,'model':'unexpected'}])

    def test_strict_entities_and_alignment(self):
        report=entity_metrics([['B-DISEASE','I-DISEASE','O']],
                              [['B-DISEASE','O','O']])
        self.assertEqual(report['gold_entities'],1)
        self.assertEqual(report['false_positive_entities'],1)
        self.assertEqual(report['false_negative_entities'],1)
        self.assertEqual(report['f1'],0)
        with self.assertRaises(ValueError):entity_metrics([['O','O']],[['O']])
        with self.assertRaises(ValueError):entity_metrics([['O']],[['B-OTHER']])

    def test_training_split_identity_is_verified(self):
        expected={'train':{'sha256':'aaa','sequences':592,'tokens':135701},
                  'dev':{'sha256':'bbb','sequences':100,'tokens':23969},
                  'test':{'sha256':'ccc','sequences':100,'tokens':24495}}
        verify_splits(expected,expected)
        changed={**expected,'train':{**expected['train'],'sha256':'different'}}
        with self.assertRaisesRegex(ValueError,'train fingerprint'):
            verify_splits(changed,expected)
        with self.assertRaisesRegex(ValueError,'inventory'):
            verify_splits({'train':expected['train']},expected)

    def test_completed_metrics_cannot_change(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'metrics.json';p.write_text('{}')
            state={'metrics_path':str(p),'metrics_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            self.assertEqual(verified_metrics_path(state),p)
            p.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'changed'):verified_metrics_path(state)


if __name__=='__main__':unittest.main()
