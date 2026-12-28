"""Same-checkpoint recurrent explanations on exact training document chunks.

Use the trained encoder and layer weights, never a reconstructed model. Every
perturbation replaces a position with UNK, preserving recurrent masks and
padding. The fixed tag is the original model's output: softmax argmax for
BiLSTM, Viterbi decoded tag for CRF (scored by its true token marginal).
"""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np

from explainers.same_model import FixedTarget
from run_artifacts import fingerprint, load_recurrent_bundle


def load_verified_recurrent(run_dir, dataset, splits, *, split="dev"):
    """Check every split and encoder provenance before inference.

    This is deliberately strict: the official benchmark uses document-level
    non-overlapping chunks. Sentence-segmented/legacy checkpoints do not
    silently enter this study.
    """
    if split not in ("dev", "test") or set(splits) != {"train", "dev", "test"}:
        raise ValueError("exact train, dev, test splits and dev/test selection required")
    model, encoder, manifest = load_recurrent_bundle(run_dir, expected_dataset=dataset)
    if manifest["evaluation"].get("segmentation") != "document" or manifest["evaluation"].get("windowing") != "non-overlapping chunks":
        raise ValueError("official document-level non-overlapping chunk checkpoint required")
    if set(manifest["splits"]) != set(splits):
        raise ValueError("manifest split coverage differs from supplied corpus")
    for key, ds in splits.items():
        if fingerprint(ds) != manifest["splits"][key]:
            raise ValueError(f"{key} corpus fingerprint differs from checkpoint manifest")
    return model, encoder, manifest


def predict_document_tags(model, encoder, dataset, *, batch_size=16):
    """Run the saved model on the identical encoder chunks as recognition."""
    from crf_layer import CRF
    x, _ = encoder.transform(dataset)
    raw = model.predict(x, batch_size=batch_size, verbose=0)
    ids = raw if isinstance(model.layers[-1], CRF) else raw.argmax(-1)
    return encoder.decode_predictions(dataset, ids)


class RecurrentScorer:
    """Reusable differentiable scorer built directly from the saved model layers.

    This class only accepts the supported Train.py architecture. Passing a
    modified/unsupported architecture fails instead of producing approximate
    scores. Explicit masks preserve valid sequence positions even when a
    baseline embedding is interpolated rather than selected by ID.
    """
    def __init__(self, model, encoder):
        import tensorflow as tf
        from crf_layer import CRF
        keras = tf.keras
        layers = list(model.layers)
        if len(layers) not in (5, 6) or not (
            isinstance(layers[0], keras.layers.InputLayer) and
            isinstance(layers[1], keras.layers.Embedding) and
            isinstance(layers[2], keras.layers.SpatialDropout1D) and
            isinstance(layers[3], keras.layers.Bidirectional) and
            isinstance(layers[3].forward_layer, keras.layers.LSTM) and
            isinstance(layers[3].backward_layer, keras.layers.LSTM) and
            isinstance(layers[4], keras.layers.TimeDistributed) and
            isinstance(layers[4].layer, keras.layers.Dense)
        ):
            raise ValueError("unsupported recurrent checkpoint architecture")
        self.model, self.encoder = model, encoder
        self.embedding, self.dropout, self.bilstm, self.dense = layers[1:5]
        if not self.embedding.mask_zero or model.input_shape[-1] != encoder.max_len:
            raise ValueError("unsupported recurrent input masking/length")
        if self.embedding.input_dim != len(encoder.word2idx) or self.dense.layer.units != len(encoder.tag2idx):
            raise ValueError("encoder/model width mismatch")
        if encoder.word2idx.get("PAD") != 0 or encoder.word2idx.get("UNK") != 1:
            raise ValueError("unsupported encoder reserved IDs")
        self.crf = layers[5] if len(layers) == 6 else None
        if self.crf is not None and not isinstance(self.crf, CRF):
            raise ValueError("unsupported recurrent output layer")
        if self.crf is not None and not hasattr(self.crf, "token_marginals"):
            raise ValueError("exact CRF marginal scorer required")
        expected_activation = "linear" if self.crf is not None else "softmax"
        if keras.activations.serialize(self.dense.layer.activation) != expected_activation:
            raise ValueError("unsupported recurrent output activation")
        self.unary_model = keras.Model(model.inputs, self.crf.input) if self.crf is not None else model
        # A reusable compiled tail avoids retracing the entire sequence scorer
        # for each perturbation, step or target. Keep batch size and targets
        # dynamic; fixed time and embedding dimensions come from checkpoint.
        spec = tf.TensorSpec([None, encoder.max_len, self.embedding.output_dim], self.embedding.compute_dtype)
        mask_spec = tf.TensorSpec([None, encoder.max_len], tf.bool)
        self._compiled_probabilities = tf.function(self._probabilities, input_signature=[spec, mask_spec])

    def _tail_outputs(self, embedded, mask):
        x = self.dropout(embedded, training=False)
        x = self.bilstm(x, mask=mask, training=False)
        return self.dense(x, training=False)

    def _probabilities(self, embedded, mask):
        values = self._tail_outputs(embedded, mask)
        return self.crf.token_marginals(values, mask=mask) if self.crf is not None else values

    def probabilities(self, embedded, mask):
        return self._compiled_probabilities(embedded, mask)

    def assert_tail_parity(self, ids):
        """Check that manual embedding path reproduces saved unary outputs."""
        import tensorflow as tf
        mask = tf.not_equal(ids, 0)
        embedded = self.embedding(ids)
        expected = self.unary_model(ids, training=False)
        actual = self._tail_outputs(embedded, mask)
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=2e-6, rtol=2e-5,
                                   err_msg="differentiable tail differs from original checkpoint")


class RecurrentWindow:
    """A fixed target in the exact non-overlapping recurrent training window.

    `words` is the complete original abstract; `.words` is only the actual
    context the model saw. `.start/.stop` map each attribution back to its
    original document. `.target.word_idx` is local; `.target_original_idx`
    is the immutable original coordinate. No attribution is invented outside
    this context. Unsupported methods, including attention, raise explicitly.
    """
    methods = ("lime", "ig")

    def __init__(self, model, encoder, words, target_word_idx, *, expected_label=None,
                 batch_size=16, scorer=None):
        import tensorflow as tf
        if not words or not isinstance(target_word_idx, (int, np.integer)) or not 0 <= target_word_idx < len(words):
            raise ValueError("target word outside original document")
        if batch_size < 1:
            raise ValueError("positive batch size required")
        self.scorer = scorer or RecurrentScorer(model, encoder)
        if self.scorer.model is not model or self.scorer.encoder is not encoder:
            raise ValueError("scorer must use the identical model and encoder")
        self.start = (int(target_word_idx) // encoder.max_len) * encoder.max_len
        self.stop = min(self.start + encoder.max_len, len(words))
        self.target_original_idx = int(target_word_idx)
        self.words = list(words[self.start:self.stop])
        self.batch_size = batch_size
        self.target_pos = self.target_original_idx - self.start
        self.baseline_id = encoder.word2idx["UNK"]
        original = np.zeros((1, encoder.max_len), dtype=np.int32)
        original[0, :len(self.words)] = [self.baseline_id if w == "PAD" else encoder.word2idx.get(w, self.baseline_id) for w in self.words]
        baseline = original.copy()
        baseline[0, :len(self.words)] = self.baseline_id
        self.ids = tf.convert_to_tensor(original)
        self.baseline = tf.convert_to_tensor(baseline)
        self.mask = tf.not_equal(self.ids, 0)
        self.scorer.assert_tail_parity(self.ids)
        self.scorer.assert_tail_parity(self.baseline)
        decoded = model(self.ids, training=False).numpy()
        label_id = int(decoded[0, self.target_pos] if self.scorer.crf is not None else decoded[0, self.target_pos].argmax())
        label = encoder.idx2tag[label_id]
        if expected_label is not None and expected_label != label:
            raise ValueError("original predicted tag differs from frozen target label")
        self.target = FixedTarget(self.target_pos, label_id, label)
        self.diagnostics = {}

    @property
    def score_semantics(self):
        return "crf marginal of original viterbi tag" if self.scorer.crf is not None else "softmax probability of original argmax tag"

    def _fixed_score(self, embedded, mask):
        return self.scorer.probabilities(embedded, mask)[:, self.target_pos, self.target.label_id]

    def score_masks(self, masks):
        import tensorflow as tf
        masks = np.asarray(masks)
        if masks.ndim != 2 or masks.shape[1] != len(self.words) or not len(masks):
            raise ValueError("mask shape must match valid word positions")
        if not np.all(np.isin(masks, [False, True])):
            raise ValueError("binary word masks required")
        scores = []
        for start in range(0, len(masks), self.batch_size):
            batch = masks[start:start + self.batch_size].astype(bool)
            ids = np.repeat(self.ids.numpy(), len(batch), axis=0)
            ids[:, :len(self.words)] = np.where(batch, ids[:, :len(self.words)], self.baseline_id)
            ids = tf.convert_to_tensor(ids)
            valid = tf.repeat(self.mask, len(batch), axis=0)
            score = self._fixed_score(self.scorer.embedding(ids), valid).numpy()
            scores.extend(score.tolist())
        result = np.asarray(scores, dtype=float)
        if result.shape != (len(masks),) or not np.isfinite(result).all() or np.any((result < 0) | (result > 1 + 1e-6)):
            raise ValueError("invalid fixed-target probability")
        return np.minimum(result, 1.0).tolist()  # only tolerated floating roundoff

    def _ig(self, n_steps):
        import tensorflow as tf
        from explainers.quality_controls import ig_completeness
        if n_steps < 2:
            raise ValueError("at least two IG steps required")
        source = self.scorer.embedding(self.ids)
        baseline = self.scorer.embedding(self.baseline)
        difference = source - baseline
        # Gauss-Legendre on [0,1] matches the Captum default quadrature.
        nodes, weights = np.polynomial.legendre.leggauss(n_steps)
        nodes, weights = (nodes + 1) / 2, weights / 2
        gradient = np.zeros(source.shape[1:], dtype=np.float64)
        for start in range(0, n_steps, self.batch_size):
            a = tf.cast(nodes[start:start+self.batch_size, None, None], source.dtype)
            z = baseline + a * difference
            with tf.GradientTape() as tape:
                tape.watch(z)
                valid = tf.repeat(self.mask, tf.shape(z)[0], axis=0)
                score = self._fixed_score(z, valid)
                total = tf.reduce_sum(score)
            g = tape.gradient(total, z)
            if g is None or not np.isfinite(g.numpy()).all():
                raise ValueError("missing or nonfinite embedding gradient")
            gradient += np.einsum("b,btd->td", weights[start:start+self.batch_size], g.numpy())
        full = (difference.numpy()[0] * gradient).sum(-1)
        if not np.isfinite(full).all() or np.any(full[len(self.words):] != 0):
            raise ValueError("nonfinite or nonzero padding attribution")
        values = full[:len(self.words)].tolist()
        source_score, baseline_score = self.score_masks([np.ones(len(self.words)), np.zeros(len(self.words))])
        self.diagnostics["ig"] = ig_completeness(values, source_score, baseline_score)
        self.diagnostics["ig"]["ig_steps"] = n_steps
        return values

    def explain(self, method, *, seed=42, n_samples=256, n_steps=25):
        if method == "lime":
            from explainers.local_surrogate import positional_lime_diagnostics
            result = positional_lime_diagnostics(len(self.words), self.score_masks,
                                                 seed=seed, n_samples=n_samples)
            values = result.pop("attributions")
            self.diagnostics[method] = result
            return values
        if method == "ig":
            return self._ig(n_steps)
        raise ValueError(f"unsupported recurrent explanation method: {method}")


def validate_persisted_test_predictions(run_dir, model, encoder, dataset):
    """Before any future held-out explanation run, independently replay tags."""
    persisted = json.loads((Path(run_dir) / "predictions.json").read_text())
    if persisted.get("y_true") != dataset.tags:
        raise ValueError("persisted held-out labels do not align with supplied corpus")
    current = predict_document_tags(model, encoder, dataset)
    if persisted.get("y_pred") != current:
        raise ValueError("restored checkpoint predictions differ from persisted benchmark")
    return current
