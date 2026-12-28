"""Synthetic integration exercise of the actual CRF scorer and resumable driver."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
try:
    import tensorflow as tf
except ImportError:
    tf = None


@unittest.skipIf(tf is None, "Optional TensorFlow runtime is not installed")
class CRFDriverSmokeTests(unittest.TestCase):
    def test_partial_resume_actual_synthetic_crf_and_failure_gate(self):
        from Train import Encoder, build_bilstm_crf, set_global_seed
        from data_loader import NERDataset
        from explainers.recurrent import RecurrentScorer, RecurrentWindow, predict_document_tags
        from explanation_protocol import load_protocol
        from run_frozen_explanation_study import (build_plan, CachedMaskScorer, window_alignment,
            score_attempt, immutable_json, run_phase, collect_attempts)

        set_global_seed(42)
        protocol = load_protocol()
        encoder = Encoder(max_len=4, vocab_size=10).fit(NERDataset(
            [['alpha', 'beta', 'gamma', 'delta', 'epsilon']],
            [['B-DISEASE', 'I-DISEASE', 'O', 'O', 'O']], 'synthetic-train'))
        model = build_bilstm_crf(len(encoder.word2idx), len(encoder.tag2idx), encoder.max_len)
        dev = NERDataset([['alpha', 'beta', 'gamma'], ['delta', 'epsilon']],
                         [['B-DISEASE', 'I-DISEASE', 'O'], ['O', 'O']], 'synthetic-dev')
        scorer = RecurrentScorer(model, encoder)
        predictions = predict_document_tags(model, encoder, dev, batch_size=2)
        registration = {'config_id': 'synthetic-smoke-config', 'checkpoint_id': 'synthetic-random-model',
                        'model_kind': 'bilstm_crf', 'model_seed': 41, 'origin': 'synthetic'}
        plan = build_plan(registration, 'dev', dev, predictions, protocol)
        self.assertTrue(plan['targets'])
        # One synthetic target exercises execution semantics only, not the
        # official target inventory or a positive scientific explanation result.
        plan['targets'] = plan['targets'][:1]
        target = plan['targets'][0]

        def factory(t):
            return RecurrentWindow(model, encoder, dev.sentences[t['document_idx']],
                                   t['word_idx'], expected_label=t['target_label'],
                                   scorer=scorer, batch_size=8)

        def fail(_):
            raise RuntimeError('deliberate synthetic setup failure')

        with tempfile.TemporaryDirectory() as output:
            directory = Path(output) / 'resume'
            window = factory(target)
            alignment = window_alignment(window, target, 'bilstm_crf')
            method, seed = plan['expected_methods'][0]
            first = score_attempt(plan, target, method, seed, window, CachedMaskScorer(window),
                                  alignment, protocol)
            self.assertEqual(first['status'], 'scored', first)
            immutable_json(directory / 'plan.json', plan)
            path = directory / 'attempts' / f"{first['attempt_id']}.json"
            immutable_json(path, first)
            original = path.read_bytes()
            summary = run_phase(directory, plan, factory, protocol)
            self.assertTrue(summary['complete'], summary)
            self.assertEqual(path.read_bytes(), original)
            rows, expected = collect_attempts(directory, plan)
            self.assertEqual(len(rows), expected)
            self.assertEqual(expected, 4)
            self.assertTrue(all(r['target_label'] == target['target_label'] and r['status'] == 'scored'
                                for r in rows))
            self.assertLess(next(r for r in rows if r['method'] == 'ig')['diagnostics']['ig_absolute_residual'], 1e-4)
            # Complete resume doesn't rerun target construction.
            self.assertEqual(run_phase(directory, plan, fail, protocol), summary)
            failed = run_phase(Path(output) / 'failed', plan, fail, protocol)
            self.assertEqual(failed['failed'], 4)
            self.assertFalse(failed['complete'])
            # Resume cannot silently replace a corrupted attempt.
            row = json.loads(path.read_text(encoding='utf-8'))
            row['word_idx'] += 1
            path.write_text(json.dumps(row), encoding='utf-8')
            with self.assertRaises(ValueError):
                collect_attempts(directory, plan)


if __name__ == '__main__':
    unittest.main()
