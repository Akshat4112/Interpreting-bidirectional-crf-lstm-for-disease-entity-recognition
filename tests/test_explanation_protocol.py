from pathlib import Path
import sys
import json
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from explanation_protocol import (BUCKETS, inventory, load_protocol, select_targets,
                                  strict_spans, verify_original_bundle, verify_retrained_bundle, ROOT)

O, B, I = 'O', 'B-DISEASE', 'I-DISEASE'


class FrozenExplanationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_protocol()
        self.gold = [[O, B, I, O, B, I, O, O, B, O, O, O], [O, B, O, O, O]]
        self.pred = [[O, B, I, O, B, O, O, O, O, B, O, I], [O, O, O, O, O]]

    def select(self, split, *args, **kwargs):
        return select_targets(split, *(args or (self.gold, self.pred)),
                              model_kind='bilstm_crf', model_seed=41,
                              protocol=self.protocol, **kwargs)

    def test_strict_spans_orphan_predictions(self):
        self.assertEqual(strict_spans([I, I, O, B, I, B, O, I]),
                         ([(3, 5), (5, 6)], [0, 1, 7]))
        with self.assertRaises(ValueError):
            strict_spans([I], gold=True)
        with self.assertRaises(ValueError):
            strict_spans(['B-CHEMICAL'])

    def test_every_bucket_fixed_label_and_position(self):
        result = self.select('test')
        coverage = result['coverage']
        self.assertEqual(coverage['candidate_counts']['exact_match'], 1)
        self.assertEqual(coverage['candidate_counts']['boundary_error'], 1)
        self.assertEqual(coverage['candidate_counts']['missed_mention'], 2)
        self.assertEqual(coverage['candidate_counts']['false_positive'], 1)
        self.assertEqual(coverage['orphan_predicted_i_tokens'], 1)
        self.assertEqual(coverage['negative_match_documents'], 2)
        self.assertEqual(coverage['empty_buckets'], [])
        by_position = {(row['document_idx'], row['word_idx']): row
                       for row in result['targets']}
        self.assertEqual(by_position[(0, 8)]['target_label'], O)
        self.assertEqual(by_position[(0, 8)]['gold_label'], B)
        self.assertEqual(by_position[(0, 9)]['target_label'], B)
        self.assertEqual(by_position[(0, 9)]['gold_label'], O)
        self.assertEqual(by_position[(0, 4)]['selected_for'], ['boundary_error'])
        self.assertEqual(len(result['targets']), len(by_position))
        for doc, word in by_position:
            self.assertEqual(by_position[doc, word]['target_label'], self.pred[doc][word])

    def test_boundary_start_and_end_positions(self):
        # Two predicted fragments overlap one gold entity; starts are unique
        # word positions, not token text or duplicated span pairs.
        gold = [[O, B, I, I, I, O]]
        pred = [[O, B, O, B, I, O]]
        result = self.select('test', gold, pred)
        boundary = [r for r in result['targets'] if 'boundary_error' in r['selected_for']]
        self.assertEqual([(r['document_idx'], r['word_idx']) for r in boundary], [(0, 1), (0, 3)])

    def test_split_id_disjoint_caps_and_hash_determinism(self):
        gold = [[B, O] for _ in range(25)]
        pred = [[B, O] for _ in range(25)]
        dev = self.select('dev', gold, pred)
        test = self.select('test', gold, pred)
        self.assertEqual(test, self.select('test', gold, pred))
        self.assertFalse({r['target_id'] for r in dev['targets']} &
                         {r['target_id'] for r in test['targets']})
        self.assertEqual(dev['coverage']['selected_counts']['exact_match'], 2)
        self.assertEqual(dev['coverage']['selected_counts']['matched_negative'], 2)
        self.assertEqual(test['coverage']['selected_counts']['exact_match'], 10)
        self.assertEqual(test['coverage']['selected_counts']['matched_negative'], 10)
        self.assertEqual(test['coverage']['unique_targets'], 20)
        self.assertEqual(test['coverage']['empty_buckets'],
                         ['missed_mention', 'boundary_error', 'false_positive'])
        nonneg_docs = {r['document_idx'] for r in test['targets']
                       if 'exact_match' in r['selected_for']}
        neg_docs = {r['document_idx'] for r in test['targets']
                    if 'matched_negative' in r['selected_for']}
        self.assertEqual(nonneg_docs, neg_docs)

    def test_no_negative_substitution_and_no_untagged_doc_matching(self):
        result = self.select('test', [[B], [O, O]], [[B], [O, O]])
        self.assertEqual(result['coverage']['candidate_counts']['matched_negative'], 0)
        self.assertEqual(result['coverage']['unique_targets'], 1)
        self.assertEqual(result['targets'][0]['target_id'], 'test:0:0')

    def test_reject_invalid_split_or_misaligned_labels(self):
        with self.assertRaises(ValueError):
            self.select('train')
        with self.assertRaises(ValueError):
            self.select('test', [[B, I]], [[B]])
        with self.assertRaises(ValueError):
            select_targets('test', [[O]], [[O]], model_kind='bilstm', model_seed=5,
                           protocol=self.protocol)

    def test_empty_inventory_reports_each_expected_seed(self):
        with tempfile.TemporaryDirectory() as root:
            rows = inventory(root, self.protocol)
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(r['status'] == 'missing' for r in rows))

    def test_self_consistent_wrong_original_is_rejected(self):
        model = self.protocol['models']['bilstm']
        reference = model['original_runs'][0]
        manifest = {'model_kind': 'bilstm', 'seed': 41, 'dataset': 'ncbi',
                    'splits': {s: {'sha256': r['normalized_sha256'],
                                  'sequences': r['documents'], 'tokens': r['tokens']}
                               for s, r in self.protocol['corpus'].items()},
                    'evaluation': {'selection': 'minimum official dev loss',
                                   'segmentation': 'document',
                                   'windowing': model['windowing']},
                    'code': {'commit': self.protocol['recognition_reference']['training_commit'],
                             'working_tree_dirty': False},
                    'artifacts': reference['artifact_sha256']}
        with patch('explanation_protocol.validate_manifest', return_value=manifest), \
             patch('explanation_protocol.digest_file', return_value=reference['manifest_sha256']):
            self.assertEqual(verify_original_bundle('fake', self.protocol), manifest)
        with patch('explanation_protocol.validate_manifest', return_value=manifest), \
             patch('explanation_protocol.digest_file', return_value='wrong'):
            with self.assertRaisesRegex(ValueError, 'differs from original'):
                verify_original_bundle('fake', self.protocol)

    def test_retrained_bundle_separate_identity_and_frozen_parameters(self):
        model = self.protocol['models']['bilstm']
        original = model['original_runs'][0]
        ref = json.loads((ROOT / self.protocol['recognition_reference']['report']).read_text())
        hp = ref['models']['bilstm']['runs'][0]['hyperparameters']
        splits = {s: {'sha256': r['normalized_sha256'], 'sequences': r['documents'],
                      'tokens': r['tokens']} for s, r in self.protocol['corpus'].items()}
        manifest = {'model_kind': 'bilstm', 'seed': 41, 'dataset': 'ncbi',
                    'splits': splits,
                    'evaluation': {'selection': 'minimum official dev loss',
                                   'segmentation': 'document',
                                   'windowing': model['windowing'], 'selected_epoch': 1,
                                   'dev_loss': [0.1] + [0.2] * 19},
                    'code': {'commit': self.protocol['recognition_reference']['training_commit'],
                             'working_tree_dirty': False},
                    'artifacts': {'model.keras': 'recreated_model_hash'},
                    'hyperparameters': hp.copy(),
                    'software': ref['models']['bilstm']['runs'][0]['software']}
        from types import SimpleNamespace
        datasets = {s: SimpleNamespace(tags=[[B]], split=s) for s in splits}
        with tempfile.TemporaryDirectory() as root:
            run = Path(root) / 'bilstm-seed41-recreated'
            run.mkdir()
            metrics = {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
            (run/'predictions.json').write_text(json.dumps({'y_true': [[B]], 'y_pred': [[B]]}))
            (run/'metrics.json').write_text(json.dumps({**metrics, 'test_tokens': 24495, 'predicted_tokens': 24495}))
            receipt = {'run_kind': 'retrained_frozen_protocol', 'run_id': run.name,
                       'frozen_plan_sha256': self.protocol['recognition_reference']['frozen_plan_sha256'],
                       'model_kind': 'bilstm', 'seed': 41, 'manifest_sha256': 'recreated',
                       'artifact_sha256': manifest['artifacts'],
                       'source_commit': manifest['code']['commit'],
                       'original_manifest_sha256': original['manifest_sha256'],
                       'manifest_equals_original': False,
                       'normalized_split_sha256': {s: fp['sha256'] for s, fp in splits.items()},
                       'metrics': metrics}
            rp = Path(root)/'receipt.json'
            rp.write_text(json.dumps(receipt))
            with patch('explanation_protocol.validate_manifest', return_value=manifest),                  patch('explanation_protocol.digest_file', return_value='recreated'),                  patch('explanation_protocol.fingerprint', side_effect=lambda ds: splits[ds.split]),                  patch('benchmark_report.entity_metrics', return_value=metrics):
                verified = verify_retrained_bundle(run, rp, datasets=datasets, protocol=self.protocol)
                self.assertEqual(verified, manifest)
                with self.assertRaisesRegex(ValueError, 'differs from original'):
                    verify_original_bundle(run, self.protocol)
                manifest['hyperparameters']['epochs'] = 1
                with self.assertRaisesRegex(ValueError, 'hyperparameters'):
                    verify_retrained_bundle(run, rp, datasets=datasets, protocol=self.protocol)
                manifest['hyperparameters']['epochs'] = 20
                receipt['manifest_equals_original'] = True
                rp.write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, 'receipt mismatch'):
                    verify_retrained_bundle(run, rp, datasets=datasets, protocol=self.protocol)


if __name__ == '__main__':
    unittest.main()
