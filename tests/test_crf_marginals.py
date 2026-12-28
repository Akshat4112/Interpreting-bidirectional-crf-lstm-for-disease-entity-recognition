"""Exact marginal and same-checkpoint regression tests for the original CRF."""
import itertools
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
try:
    import tensorflow as tf
except ImportError:
    tf = None


def enumerate_paths(emissions, transitions):
    """Independent tiny, unconstrained CRF oracle, including all BIO paths."""
    time, tags = emissions.shape
    paths = np.array(list(itertools.product(range(tags), repeat=time)))
    scores = np.asarray([
        sum(emissions[t, path[t]] for t in range(time))
        + sum(transitions[a, b] for a, b in zip(path, path[1:]))
        for path in paths
    ], dtype=np.float64)
    weights = np.exp(scores - np.max(scores))
    weights /= weights.sum()
    return np.array([[weights[paths[:, t] == k].sum() for k in range(tags)]
                     for t in range(time)])


class OfficialIdentityTests(unittest.TestCase):
    def test_receipt_classification_and_fail_closed_official_metadata(self):
        """Exercise receipt comparisons only; no real checkpoint is loaded here."""
        import copy
        import json
        from unittest.mock import patch
        from verify_crf_marginals import OFFICIAL_RESULTS, verify_identity
        results = json.loads(OFFICIAL_RESULTS.read_text(encoding="utf-8"))
        protocol = results["protocol"]
        receipt = results["models"]["bilstm_crf"]["runs"][0]
        splits = {split: {"sha256": digest,
                          "sequences": protocol["corpus"]["splits"][split]["unique_documents"],
                          "tokens": protocol["corpus"]["splits"][split]["tokens"]}
                  for split, digest in results["official_normalized_split_sha256"].items()}
        manifest = {"dataset": "ncbi", "model_kind": "bilstm_crf", "seed": receipt["seed"],
                    "splits": splits, "artifacts": dict(receipt["artifact_sha256"]),
                    "hyperparameters": dict(protocol["recurrent"]),
                    "evaluation": {"segmentation": "document", "windowing": "non-overlapping chunks",
                                   "selection": "minimum official dev loss"}}
        with tempfile.TemporaryDirectory() as root:
            bundle = Path(root)
            (bundle / "manifest.json").write_text("mocked identity metadata", encoding="utf-8")
            dev = bundle / "dev.iob"
            dev.write_text("mocked development bytes", encoding="utf-8")
            dev_sha = protocol["corpus"]["splits"]["dev"]["bio_sha256"]
            original_sha = receipt["manifest_sha256"]
            with patch("verify_crf_marginals.validate_manifest", return_value=manifest), \
                    patch("verify_crf_marginals.load_iob"), \
                    patch("verify_crf_marginals.fingerprint", return_value=splits["dev"]), \
                    patch("verify_crf_marginals.digest_file", side_effect=lambda path: dev_sha if path == dev else original_sha):
                verified, _, _ = verify_identity(bundle, dev, original_sha, "original-benchmark")
                self.assertEqual(verified["artifacts"], receipt["artifact_sha256"])
                with self.assertRaisesRegex(ValueError, "must not be labeled retrained"):
                    verify_identity(bundle, dev, original_sha, "retrained-official")
            replacement = copy.deepcopy(manifest)
            replacement["artifacts"]["model.keras"] = "f" * 64
            new_sha = "e" * 64
            with patch("verify_crf_marginals.validate_manifest", return_value=replacement), \
                    patch("verify_crf_marginals.load_iob"), \
                    patch("verify_crf_marginals.fingerprint", return_value=splits["dev"]), \
                    patch("verify_crf_marginals.digest_file", side_effect=lambda path: dev_sha if path == dev else new_sha):
                verified, _, _ = verify_identity(bundle, dev, new_sha, "retrained-official")
                self.assertEqual(verified["artifacts"]["model.keras"], "f" * 64)
                with self.assertRaisesRegex(ValueError, "does not match an original"):
                    verify_identity(bundle, dev, new_sha, "original-benchmark")
                replacement["hyperparameters"]["epochs"] += 1
                with self.assertRaisesRegex(ValueError, "Frozen recurrent hyperparameter mismatch"):
                    verify_identity(bundle, dev, new_sha, "retrained-official")


@unittest.skipIf(tf is None, "TensorFlow optional environment is not installed")
class CRFMarginalTests(unittest.TestCase):
    def setUp(self):
        from crf_layer import CRF
        self.layer = CRF(3)
        self.emissions = np.array([
            [[0.2, 1.2, -0.5], [1.4, -0.5, 0.1], [-0.8, 0.3, 0.2], [3, -4, 2]],
            [[1, -0.3, 2.0], [0.2, 0.9, 0.1], [0.6, -0.9, 0.2], [-0.2, 1.1, 0.4]],
        ], dtype=np.float64)
        self.transitions = np.array([[0.3, -0.8, 0.4], [0.7, -0.1, 0.9], [-0.5, 0.2, 0.1]], dtype=np.float32)
        self.layer(tf.constant(self.emissions, dtype=tf.float32))
        self.layer.transitions.assign(self.transitions)

    def test_exact_oracle_mixed_lengths_and_predictions_unchanged(self):
        for lengths in ([1, 4], [2, 3], [4, 4]):
            mask = tf.sequence_mask(lengths, 4)
            emissions = tf.constant(self.emissions, dtype=tf.float32)
            before = self.layer(emissions, mask=mask).numpy()
            cached_potentials = self.layer._last_potentials
            cached_mask = self.layer._last_mask
            actual = self.layer.token_marginals(emissions, mask).numpy()
            self.assertIs(self.layer._last_potentials, cached_potentials)
            self.assertIs(self.layer._last_mask, cached_mask)
            for i, length in enumerate(lengths):
                expected = enumerate_paths(self.emissions[i, :length], self.transitions)
                np.testing.assert_allclose(actual[i, :length], expected, atol=1e-6)
                np.testing.assert_allclose(actual[i, :length].sum(-1), 1.0, atol=1e-6)
                np.testing.assert_array_equal(actual[i, length:], 0.0)
            np.testing.assert_array_equal(self.layer(emissions, mask=mask).numpy(), before)

    def test_length_one_and_no_mask(self):
        # A one-token sequence has no transition contribution.
        one = tf.constant(self.emissions[:1, :1])
        actual = self.layer.token_marginals(one).numpy()
        np.testing.assert_allclose(actual, tf.nn.softmax(one, axis=-1).numpy(), atol=1e-12)
        full = self.layer.token_marginals(self.emissions).numpy()
        for i in range(len(full)):
            np.testing.assert_allclose(full[i], enumerate_paths(self.emissions[i], self.transitions), atol=1e-12)

    def test_padding_independence_large_offsets_and_gradient(self):
        mask = tf.sequence_mask([2, 4], 4)
        original = self.layer.token_marginals(self.emissions, mask).numpy()
        padded = self.emissions.copy()
        padded[0, 2:] = [[np.nan, np.inf, -np.inf], [1e30, -1e30, 0.0]]
        var = tf.Variable(padded)
        with tf.GradientTape() as tape:
            actual = self.layer.token_marginals(var, mask)
            probability = actual[0, 1, 1] + actual[1, 3, 2]
        gradients = tape.gradient(probability, [var, self.layer.transitions])
        np.testing.assert_allclose(actual.numpy(), original, atol=1e-12)
        for gradient in gradients:
            self.assertIsNotNone(gradient)
            self.assertTrue(np.all(np.isfinite(gradient.numpy())))
        np.testing.assert_array_equal(gradients[0].numpy()[0, 2:], 0.0)
        # A different unary offset at each timestep and a global transition
        # offset leave all relative path scores unchanged.
        shifted = self.emissions + np.arange(1, 5)[None, :, None] * 1e5
        shifted = self.layer.token_marginals(shifted, mask).numpy()
        np.testing.assert_allclose(shifted, original, atol=1e-10)

    def test_fixed_target_gradient_matches_finite_differences(self):
        var = tf.Variable(self.emissions)
        mask = tf.sequence_mask([2, 4], 4)
        with tf.GradientTape() as tape:
            probability = self.layer.token_marginals(var, mask)[1, 1, 2]
        unary_grad, transition_grad = tape.gradient(probability, [var, self.layer.transitions])
        # Compare derivatives of the actual fixed-label probability with the
        # independent enumeration (not another invocation of implementation).
        epsilon = 1e-4
        for index in [(1, 0, 2), (1, 1, 2), (1, 3, 0), (0, 1, 0)]:
            plus, minus = self.emissions.copy(), self.emissions.copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            expected = (enumerate_paths(plus[1], self.transitions)[1, 2]
                        - enumerate_paths(minus[1], self.transitions)[1, 2]) / (2 * epsilon)
            self.assertAlmostEqual(float(unary_grad[index]), expected, places=7)
        for index in [(0, 1), (2, 0), (1, 2)]:
            plus, minus = self.transitions.astype(np.float64), self.transitions.astype(np.float64)
            plus[index] += epsilon
            minus[index] -= epsilon
            expected = (enumerate_paths(self.emissions[1], plus)[1, 2]
                        - enumerate_paths(self.emissions[1], minus)[1, 2]) / (2 * epsilon)
            self.assertAlmostEqual(float(transition_grad[index]), expected, places=6)

    def test_graph_dynamic_length_and_finite_extreme_scores(self):
        @tf.function(input_signature=[tf.TensorSpec([None, None, 3], tf.float32),
                                      tf.TensorSpec([None, None], tf.bool)])
        def probabilities(emissions, mask):
            return self.layer.token_marginals(emissions, mask)

        for time in (1, 4):
            emissions = tf.constant(self.emissions[:, :time] * 2000, dtype=tf.float32)
            mask = tf.ones((2, time), dtype=tf.bool)
            actual = probabilities(emissions, mask).numpy()
            self.assertTrue(np.all(np.isfinite(actual)))
            np.testing.assert_allclose(actual.sum(-1), 1.0, atol=1e-6)
            for i in range(2):
                np.testing.assert_allclose(actual[i], enumerate_paths(emissions.numpy()[i], self.transitions), atol=1e-6)

    def test_invalid_inputs(self):
        valid = tf.constant(self.emissions[:1])
        invalid_cases = [
            (valid, tf.constant([[False] * 4])),
            (valid, tf.constant([[True, False, True, False]])),
            (valid, tf.constant([[True, True]])),
            (valid, tf.constant([True] * 4)),
            (valid[:, :, :2], None),
            (valid[:, :0], None),
            (valid[:0], None),
            (tf.constant([[[np.nan, 0., 0.]]]), None),
        ]
        for emissions, mask in invalid_cases:
            with self.subTest(shape=emissions.shape, mask=mask):
                with self.assertRaises((ValueError, tf.errors.InvalidArgumentError)):
                    self.layer.token_marginals(emissions, mask)
        with self.assertRaises(ValueError):
            self.layer.token_marginals(tf.cast(valid, tf.int32))
        with self.assertRaises(ValueError):
            self.layer.token_marginals(valid, tf.ones((1, 4), dtype=tf.int32))
        self.layer.transitions.assign(tf.fill((3, 3), np.nan))
        with self.assertRaises(tf.errors.InvalidArgumentError):
            self.layer.token_marginals(valid)

    def test_marginal_same_trained_checkpoint_reload_and_embedding_gradients(self):
        from Train import build_bilstm_crf, set_global_seed
        set_global_seed(42)
        model = build_bilstm_crf(8, 3, 4)
        x = tf.constant([[1, 2, 0, 0], [3, 4, 5, 6]], dtype=tf.int32)
        y = tf.constant([[0, 1, 0, 0], [0, 1, 2, 0]], dtype=tf.int32)
        loss = model.train_on_batch(x, y)
        self.assertTrue(np.all(np.isfinite(loss)))
        mask = tf.not_equal(x, 0)

        def actual_outputs(checkpoint):
            crf = checkpoint.get_layer("crf")
            unary = tf.keras.Model(checkpoint.input, crf.input)(x, training=False)
            return checkpoint(x, training=False).numpy(), crf.token_marginals(unary, mask).numpy()

        expected_predictions, expected_marginals = actual_outputs(model)
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "model.keras")
            model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            predictions, marginals = actual_outputs(restored)
            np.testing.assert_array_equal(predictions, expected_predictions)
            np.testing.assert_allclose(marginals, expected_marginals, atol=1e-6)
            target_tag = expected_predictions[1, 1]
            # Reuse the same loaded emission network and explicitly preserve
            # right-padding in embedding-space attribution.
            embedding, dropout, bilstm, dense, crf = restored.layers[1:]
            embeddings = tf.Variable(embedding(x))
            with tf.GradientTape() as tape:
                hidden = dropout(embeddings, training=False)
                hidden = bilstm(hidden, mask=mask, training=False)
                emissions = dense(hidden, training=False)
                probability = crf.token_marginals(emissions, mask)[1, 1, target_tag]
            gradient = tape.gradient(probability, embeddings)
            self.assertAlmostEqual(float(probability), float(marginals[1, 1, target_tag]), places=6)
            self.assertIsNotNone(gradient)
            self.assertTrue(np.all(np.isfinite(gradient.numpy())))
            self.assertGreater(float(tf.linalg.norm(gradient)), 0.0)
            # Exercise the actual CLI verifier on a synthetic, genuinely trained
            # checkpoint with a manifest. No official-corpus claim is made.
            from Train import Encoder
            from data_loader import NERDataset, load_iob
            from run_artifacts import (digest_file, new_run_dir, split_fingerprints,
                                       write_json, write_manifest)
            from verify_crf_marginals import verify_checkpoint, verify_identity
            root = Path(root)
            run = new_run_dir(root, "bilstm_crf", 42)
            restored.save(run / "model.keras")
            encoder = Encoder(max_len=4, vocab_size=6)
            encoder.word2idx = {"PAD": 0, "UNK": 1, "a": 2, "b": 3,
                                "c": 4, "d": 5, "e": 6, "f": 7}
            encoder.tag2idx = {"O": 0, "B-DISEASE": 1, "I-DISEASE": 2}
            encoder.save(run / "encoder.json")
            dev_path = root / "dev.iob"
            dev_path.write_text("unknown\tO\na\tB-DISEASE\n\nb\tO\nc\tO\nd\tB-DISEASE\ne\tI-DISEASE\n", encoding="utf-8")
            dev = load_iob(dev_path, segment="document")
            train = NERDataset([["train"]], [["O"]], "train")
            test = NERDataset([["test"]], [["O"]], "test")
            # Minimal synthetic fixture receipt; the verifier does not read
            # held-out predictions or metrics, but still verifies their hashes.
            write_json(run / "metrics.json", {"fixture": True})
            write_json(run / "predictions.json", {"fixture": True})
            write_manifest(run, model_kind="bilstm_crf", dataset="synthetic", seed=42,
                           splits=split_fingerprints(train=train, dev=dev, test=test),
                           hyperparameters={"max_len": 4, "vocab_size": 6,
                                            "tag2idx": encoder.tag2idx},
                           evaluation={"segmentation": "document", "windowing": "non-overlapping chunks"})
            digest = digest_file(run / "manifest.json")
            report = verify_checkpoint(run, dev_path, digest, "synthetic")
            self.assertEqual(report["origin"], "synthetic")
            self.assertEqual(report["dev_coverage_check"], {"documents": 2, "tokens": 6})
            self.assertTrue(report["viterbi_invariance"])
            self.assertFalse(report["heldout_inference_performed"])
            self.assertTrue(report["finite_embedding_gradient"])
            self.assertLess(report["max_partition_gradient_delta"], 2e-5)
            with self.assertRaisesRegex(ValueError, "Manifest digest"):
                verify_identity(run, dev_path, "0" * 64, "synthetic")
            with self.assertRaisesRegex(ValueError, "Dataset does not match"):
                verify_identity(run, dev_path, digest, "original-benchmark")
            dev_path.write_text("different\tO\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Development split mismatch"):
                verify_identity(run, dev_path, digest, "synthetic")
            (run / "metrics.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Artifact hash mismatch"):
                verify_identity(run, dev_path, digest, "synthetic")


if __name__ == "__main__":
    unittest.main()
