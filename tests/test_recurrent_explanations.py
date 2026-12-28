"""Offline exact-checkpoint recurrent explanation tests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from data_loader import NERDataset
from explainers.recurrent import (RecurrentWindow, RecurrentScorer, load_verified_recurrent,
                                  predict_document_tags, validate_persisted_test_predictions)
from run_recurrent_explanation import run_dev_smoke

try:
    import tensorflow as tf
except ImportError:
    tf = None


@unittest.skipIf(tf is None, "TensorFlow optional environment is not installed")
class RecurrentExplanationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Train import train_and_eval
        cls.parent = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.parent.cleanup)
        cls.splits = {
            "train": NERDataset([["t", "disease", "x", "x", "disease", "PAD"], ["other", "disease", "symptom"]],
                                [["O", "B-DISEASE", "O", "O", "B-DISEASE", "I-DISEASE"], ["O", "B-DISEASE", "O"]], "train"),
            "dev": NERDataset([["other", "disease", "x", "x", "disease", "disease", "PAD"], ["other", "novel", "disease"]],
                              [["O", "B-DISEASE", "O", "O", "B-DISEASE", "I-DISEASE", "O"], ["O", "O", "B-DISEASE"]], "dev"),
            "test": NERDataset([["x", "disease", "new", "PAD", "other", "disease", "symptom"]],
                               [["O", "B-DISEASE", "I-DISEASE", "O", "O", "B-DISEASE", "O"]], "test"),
        }
        cls.runs = {}
        for model in ("bilstm", "bilstm_crf"):
            result = train_and_eval(cls.splits["train"], cls.splits["test"],
                dev_ds=cls.splits["dev"], dataset="synthetic", segment="document",
                model_kind=model, epochs=1, batch_size=2, seed=41, max_len=4,
                vocab_size=10, save_dir=cls.parent.name)
            cls.runs[model] = result["run_dir"]

    def test_analytic_single_token_attribution(self):
        # Single real token with one nonzero candidate-gate input, all other
        # weights zero: h = 0.5*tanh(0.5*tanh(x)); P(B) = sigmoid(h).
        from Train import Encoder
        from crf_layer import CRF
        enc = Encoder(max_len=4).fit(NERDataset([["disease", "other"]],
                                               [["B-DISEASE", "O"]], "fixture"))
        k = tf.keras
        for use_crf in (False, True):
            with self.subTest(use_crf=use_crf):
                inp = k.Input((4,))
                embed = k.layers.Embedding(len(enc.word2idx), 1, mask_zero=True)
                x = k.layers.SpatialDropout1D(0.0)(embed(inp))
                rec = k.layers.Bidirectional(k.layers.LSTM(1, return_sequences=True))
                x = rec(x)
                dense = k.layers.TimeDistributed(k.layers.Dense(2, activation=None if use_crf else "softmax"))
                x = dense(x)
                if use_crf:
                    crf = CRF(2)
                    x = crf(x)
                model = k.Model(inp, x)
                table = np.zeros((len(enc.word2idx),1), np.float32)
                table[enc.word2idx["disease"],0] = 1.
                embed.set_weights([table])
                rec.forward_layer.set_weights([np.array([[0,0,1,0]], np.float32),
                    np.zeros((1,4), np.float32), np.zeros(4, np.float32)])
                rec.backward_layer.set_weights([np.zeros((1,4), np.float32),
                    np.zeros((1,4), np.float32), np.zeros(4, np.float32)])
                dense.layer.set_weights([np.array([[0,1],[0,0]], np.float32), np.zeros(2,np.float32)])
                if use_crf:
                    crf.set_weights([np.array([[1.,-2.],[-3.,2.]], np.float32)])
                w = RecurrentWindow(model, enc, ["disease"], 0)
                expected = 1 / (1 + np.exp(-0.5*np.tanh(0.5*np.tanh(1))))
                self.assertEqual(w.target.label, "B-DISEASE")
                self.assertAlmostEqual(w.score_masks([[1]])[0], expected, places=6)
                self.assertAlmostEqual(w.score_masks([[0]])[0], .5, places=6)
                self.assertAlmostEqual(w.explain("ig", n_steps=25)[0], expected-.5, places=6)
                self.assertGreater(w.explain("lime", n_samples=256)[0], 0.)

    def test_roundtrip_exact_output_targets_and_signed_ig(self):
        for kind, run in self.runs.items():
            with self.subTest(kind=kind):
                model, enc, _ = load_verified_recurrent(run, "synthetic", self.splits)
                dev = self.splits["dev"]
                tags = predict_document_tags(model, enc, dev, batch_size=2)
                scorer = RecurrentScorer(model, enc)
                window = RecurrentWindow(model, enc, dev.sentences[0], 5,
                                         expected_label=tags[0][5], batch_size=8, scorer=scorer)
                self.assertEqual((window.start, window.stop, window.target.word_idx,
                                  window.target_original_idx), (4, 7, 1, 5))
                self.assertEqual(window.words, ["disease", "disease", "PAD"])
                self.assertEqual(window.ids.numpy()[0, 0], window.ids.numpy()[0, 1])
                self.assertEqual(window.ids.numpy()[0, 2:].tolist(), [1, 0])
                self.assertEqual(window.mask.numpy().tolist(), [[True, True, True, False]])
                direct = model(window.ids, training=False).numpy()
                if kind == "bilstm":
                    expected = direct[0, 1, window.target.label_id]
                else:
                    self.assertEqual(direct[0, 1], window.target.label_id)
                    from crf_layer import CRF
                    emissions = scorer.unary_model(window.ids, training=False)
                    expected = scorer.crf.token_marginals(emissions, mask=window.mask).numpy()[0, 1, window.target.label_id]
                self.assertAlmostEqual(window.score_masks([[1, 1, 1]])[0], float(expected), places=5)
                # Independently score the two same-token omissions. The token
                # spelling is repeated, but each mask changes only its own ID.
                for j in (0, 1):
                    ids = window.ids.numpy().copy(); ids[0, j] = 1
                    unary = scorer.unary_model(ids, training=False)
                    expected = (scorer.crf.token_marginals(unary, mask=window.mask)
                                if kind == "bilstm_crf" else unary).numpy()[0, 1, window.target.label_id]
                    mask = [1, 1, 1]; mask[j] = 0
                    self.assertAlmostEqual(window.score_masks([mask])[0], float(expected), places=5)
                original, base = window.score_masks([[1,1,1], [0,0,0]])
                lime = window.explain("lime", n_samples=24)
                ig = window.explain("ig", n_steps=25)
                self.assertEqual(len(lime), 3); self.assertEqual(len(ig), 3)
                self.assertTrue(np.isfinite(lime).all() and np.isfinite(ig).all())
                self.assertLess(abs(sum(ig) - (original - base)), 3e-4)
                self.assertGreater(np.max(np.abs(ig)), 1e-7)
                self.assertEqual(ig[2], 0.0) # already UNK, as it was in training
                self.assertIn("surrogate_weighted_rmse", window.diagnostics["lime"])
                self.assertIn("ig_steps", window.diagnostics["ig"])
                with self.assertRaisesRegex(ValueError, "unsupported"):
                    window.explain("attention")
                with self.assertRaisesRegex(ValueError, "frozen target"):
                    RecurrentWindow(model, enc, dev.sentences[0], 5, expected_label="wrong", scorer=scorer)
                with self.assertRaisesRegex(ValueError, "binary"):
                    window.score_masks([[1, .2, 1]])
                validate_persisted_test_predictions(run, model, enc, self.splits["test"])

    def test_dev_cli_receipts_and_fail_closed(self):
        for kind, run in self.runs.items():
            with self.subTest(kind=kind):
                out = Path(self.parent.name) / f"{kind}-receipt.json"
                self.assertEqual(run_dev_smoke(run, "synthetic", self.splits, 0, 5, out,
                                               n_samples=24, n_steps=12), 0)
                receipt = json.loads(out.read_text())
                self.assertEqual(receipt["split"], "dev")
                self.assertEqual([r["status"] for r in receipt["methods"]], ["scored", "scored"])
                for method in receipt["methods"]:
                    self.assertEqual([r["word_idx"] for r in method["attributions"]], [4,5,6])
                with self.assertRaises(FileExistsError):
                    run_dev_smoke(run, "synthetic", self.splits, 0, 5, out)
                bad = dict(self.splits)
                bad["dev"] = NERDataset([["changed"]], [["O"]], "dev")
                with self.assertRaisesRegex(ValueError, "dev corpus fingerprint"):
                    load_verified_recurrent(run, "synthetic", bad)
                out = out.with_name(kind+"-bad.json")
                self.assertEqual(run_dev_smoke(run, "synthetic", bad, 0, 5, out), 2)
                self.assertTrue(all(r["status"] == "failed" and "attributions" not in r
                                    for r in json.loads(out.read_text())["methods"]))
