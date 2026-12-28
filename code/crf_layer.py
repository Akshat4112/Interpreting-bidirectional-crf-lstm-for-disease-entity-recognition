"""
Minimal linear-chain CRF layer for Keras / TF 2.x.

Self-contained — no `keras-contrib` or `tensorflow-addons` (both
unmaintained as of 2025). Implements:

  - log-likelihood loss via the forward algorithm
  - Viterbi decoding at inference
  - differentiable token-tag marginals via masked forward-backward

Inputs to `call(unary_scores)` are emission scores of shape
`(batch, max_len, n_tags)`. The layer adds learned transition scores of
shape `(n_tags, n_tags)`. Start and end scores are fixed at zero. During training the
forward algorithm computes `log Z`; the loss is `-log P(y | x)`.

Padding is detected via the propagated Keras mask (set
`mask_zero=True` on the embedding upstream).
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="disease_ner")
class CRF(layers.Layer):
    def __init__(self, n_tags: int, **kwargs):
        super().__init__(**kwargs)
        if n_tags < 1:
            raise ValueError("n_tags must be positive")
        self.n_tags = n_tags
        self.supports_masking = True

    def build(self, input_shape):
        self.transitions = self.add_weight(
            name="transitions",
            shape=(self.n_tags, self.n_tags),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def get_config(self):
        return {**super().get_config(), "n_tags": self.n_tags}

    def call(self, inputs, mask=None):
        # Cache potentials + mask so `loss` and `accuracy` can recover them
        # without re-threading them through the Keras API. This pattern is
        # intentional - it avoids needing a custom Model subclass.
        self._last_potentials = inputs
        self._last_mask = mask
        seq_len = self._sequence_lengths(inputs, mask)
        tf.debugging.assert_positive(seq_len, message="CRF does not support empty sequences")
        if mask is not None:
            tf.debugging.assert_equal(
                tf.cast(mask, tf.bool), tf.sequence_mask(seq_len, tf.shape(inputs)[1]),
                message="CRF requires right-padded contiguous masks",
            )
        return self._viterbi_decode(inputs, seq_len)

    # ------------------------------------------------------------------
    def _sequence_lengths(self, inputs, mask):
        if mask is None:
            return tf.fill([tf.shape(inputs)[0]], tf.shape(inputs)[1])
        return tf.reduce_sum(tf.cast(mask, tf.int32), axis=-1)

    def _log_norm(self, potentials, seq_len):
        # Forward algorithm; potentials: (B, T, N).
        first = potentials[:, 0, :]
        rest = potentials[:, 1:, :]

        def step(prev, cur):
            # prev: (B, N), cur: (B, N)
            broadcast = tf.expand_dims(prev, 2) + self.transitions  # (B, N, N)
            return cur + tf.reduce_logsumexp(broadcast, axis=1)

        # tf.scan over time axis
        rest_t = tf.transpose(rest, [1, 0, 2])  # (T-1, B, N)
        alphas = tf.scan(step, rest_t, initializer=first)
        last = tf.concat([tf.expand_dims(first, 0), alphas], axis=0)
        # gather alpha at seq_len-1 per batch row
        idx = tf.stack([seq_len - 1, tf.range(tf.shape(potentials)[0])], axis=1)
        last_per_row = tf.gather_nd(last, idx)
        return tf.reduce_logsumexp(last_per_row, axis=-1)

    def token_marginals(self, potentials, mask=None):
        """Return exact ``P(y_t=k | x)`` of this trained linear-chain CRF.

        ``potentials`` must be the actual pre-CRF emissions, not the integer
        Viterbi output; ``mask`` is a boolean, right-padded contiguous token
        mask. The returned shape is ``(batch, time, n_tags)`` and padded
        positions are zero (not probability distributions). No BIO transition
        constraints are imposed beyond the model's learned transition matrix:
        this is the same unconstrained CRF as the training loss and decoder,
        with fixed zero start/end scores. In particular a marginal is not a
        Viterbi confidence or a whole-span probability.

        Forward/backward messages are computed in log space and normalized at
        every step. Their arbitrary per-step normalizers cancel in the token
        softmax. This is differentiable with respect to the input emissions
        and the actual learned transition weights, and does not mutate the
        cached loss/accuracy state or the serialized layer configuration.
        """
        if not self.built:
            raise ValueError("Build or load the CRF before computing marginals")
        potentials = tf.convert_to_tensor(potentials)
        if not potentials.dtype.is_floating:
            raise ValueError("CRF marginals require floating-point emissions")
        # Avoid accumulating scores in reduced precision under mixed precision.
        dtype = tf.float64 if potentials.dtype == tf.float64 else tf.float32
        potentials = tf.cast(potentials, dtype)
        tf.debugging.assert_rank(potentials, 3, message="CRF emissions must have rank 3")
        shape = tf.shape(potentials)
        batch, time = shape[0], shape[1]
        tf.debugging.assert_positive(batch, message="CRF requires a nonempty batch")
        tf.debugging.assert_positive(time, message="CRF requires at least one timestep")
        tf.debugging.assert_equal(shape[2], self.n_tags, message="CRF tag dimension mismatch")
        if mask is None:
            mask = tf.ones(shape[:2], dtype=tf.bool)
        else:
            mask = tf.convert_to_tensor(mask)
            if mask.dtype != tf.bool:
                raise ValueError("CRF marginal mask must be boolean")
            tf.debugging.assert_rank(mask, 2, message="CRF mask must have rank 2")
            tf.debugging.assert_equal(tf.shape(mask), shape[:2], message="CRF mask shape mismatch")
        lengths = self._sequence_lengths(potentials, mask)
        tf.debugging.assert_positive(lengths, message="CRF does not support empty sequences")
        tf.debugging.assert_equal(mask, tf.sequence_mask(lengths, time),
                                  message="CRF requires right-padded contiguous masks")
        # Padded emissions may be arbitrary and must never affect valid tokens
        # or gradients. In particular, sanitize them before log-space math.
        emissions = tf.where(mask[..., None], potentials, tf.zeros_like(potentials))
        transitions = tf.cast(self.transitions, dtype)
        tf.debugging.assert_all_finite(emissions, "Nonfinite CRF emissions at valid positions")
        tf.debugging.assert_all_finite(transitions, "Nonfinite CRF transitions")
        # Path-independent scalar shifts preserve probabilities while keeping
        # intermediate scores centered even for long sequences.
        emissions = emissions - tf.reduce_max(emissions, axis=-1, keepdims=True)
        transitions = transitions - tf.reduce_max(transitions)

        first = tf.nn.log_softmax(emissions[:, 0, :], axis=-1)
        alphas = tf.TensorArray(dtype, size=time).write(0, first)

        def forward(t, previous, messages):
            score = emissions[:, t, :] + tf.reduce_logsumexp(
                previous[..., None] + transitions, axis=1)
            current = tf.nn.log_softmax(score, axis=-1)
            return t + 1, current, messages.write(t, current)

        _, _, alphas = tf.while_loop(lambda t, *_: t < time, forward,
                                     (1, first, alphas))

        # Each row has its own end token. For a suffix padded timestep, or the
        # last valid timestep, the backward message is the zero boundary score.
        last = tf.zeros_like(first)
        betas = tf.TensorArray(dtype, size=time).write(time - 1, last)

        def backward(t, following, messages):
            score = tf.reduce_logsumexp(
                transitions + (emissions[:, t + 1, :] + following)[:, None, :], axis=2)
            normalized = tf.nn.log_softmax(score, axis=-1)
            current = tf.where(mask[:, t + 1, None], normalized, tf.zeros_like(normalized))
            return t - 1, current, messages.write(t, current)

        _, _, betas = tf.while_loop(lambda t, *_: t >= 0, backward,
                                    (time - 2, last, betas))
        log_joint = tf.transpose(alphas.stack() + betas.stack(), [1, 0, 2])
        probabilities = tf.nn.softmax(log_joint, axis=-1)
        probabilities = tf.where(mask[..., None], probabilities, tf.zeros_like(probabilities))
        tf.debugging.assert_all_finite(probabilities, "Nonfinite CRF marginals")
        return probabilities

    def _seq_score(self, potentials, tag_ids, seq_len):
        # Sum of unary + transition scores along the gold sequence.
        B = tf.shape(potentials)[0]
        T = tf.shape(potentials)[1]
        mask = tf.sequence_mask(seq_len, T, dtype=potentials.dtype)
        # Unary
        gather_idx = tf.stack(
            [
                tf.repeat(tf.range(B), T),
                tf.tile(tf.range(T), [B]),
                tf.reshape(tag_ids, [-1]),
            ],
            axis=1,
        )
        unary = tf.reshape(tf.gather_nd(potentials, gather_idx), [B, T])
        unary_score = tf.reduce_sum(unary * mask, axis=-1)
        # Transitions
        prev = tag_ids[:, :-1]
        nxt = tag_ids[:, 1:]
        trans = tf.gather_nd(
            self.transitions, tf.stack([prev, nxt], axis=-1)
        )
        trans_mask = mask[:, 1:] * mask[:, :-1]
        trans_score = tf.reduce_sum(trans * trans_mask, axis=-1)
        return unary_score + trans_score

    def _viterbi_decode(self, potentials, seq_len):
        # potentials: (B, T, N)
        B = tf.shape(potentials)[0]
        T = tf.shape(potentials)[1]
        first = potentials[:, 0, :]  # (B, N)

        def step(state, cur):
            prev_score, prev_back = state  # (B, N), (B, N)
            broadcast = tf.expand_dims(prev_score, 2) + self.transitions  # (B, N, N)
            best = tf.reduce_max(broadcast, axis=1) + cur  # (B, N)
            back = tf.argmax(broadcast, axis=1, output_type=tf.int32)  # (B, N)
            return best, back

        rest_t = tf.transpose(potentials[:, 1:, :], [1, 0, 2])  # (T-1, B, N)
        init = (first, tf.zeros_like(first, dtype=tf.int32))
        scores, backs = tf.scan(step, rest_t, initializer=init)
        # scores: (T-1, B, N), backs: (T-1, B, N)
        last_score = tf.concat([tf.expand_dims(first, 0), scores], axis=0)
        last_idx = tf.stack([seq_len - 1, tf.range(B)], axis=1)
        final = tf.gather_nd(last_score, last_idx)  # (B, N)
        last_tag = tf.argmax(final, axis=-1, output_type=tf.int32)  # (B,)

        # Walk the batch time axis backwards, but start each row at its
        # own last valid token. Padding backpointers must never be followed.
        backs_padded = tf.concat([tf.zeros([1, B, self.n_tags], tf.int32), backs], axis=0)

        def body(t, tags, cur):
            active = t < seq_len
            tags = tags.write(t, tf.where(active, cur, tf.zeros_like(cur)))
            prev = tf.gather_nd(backs_padded[t], tf.stack([tf.range(B), cur], axis=1))
            cur = tf.where(active, prev, cur)
            return t - 1, tags, cur

        tags_ta = tf.TensorArray(dtype=tf.int32, size=T)
        _, tags_ta, _ = tf.while_loop(
            lambda t, *_: t >= 0, body, [T - 1, tags_ta, last_tag]
        )
        return tf.transpose(tags_ta.stack(), [1, 0])

    # ------------------------------------------------------------------
    # Loss + accuracy hooks used by build_bilstm_crf in Train.py
    # ------------------------------------------------------------------
    def loss(self, y_true, y_pred_unused):
        # y_pred_unused is the Viterbi decode; we use cached potentials.
        potentials = self._last_potentials
        mask = self._last_mask
        seq_len = self._sequence_lengths(potentials, mask)
        y_true = tf.cast(tf.squeeze(y_true, axis=-1) if len(y_true.shape) == 3 else y_true, tf.int32)
        log_norm = self._log_norm(potentials, seq_len)
        seq_score = self._seq_score(potentials, y_true, seq_len)
        return tf.reduce_mean(log_norm - seq_score)

    def accuracy(self, y_true, y_pred):
        y_true = tf.cast(tf.squeeze(y_true, axis=-1) if len(y_true.shape) == 3 else y_true, tf.int32)
        y_pred = tf.cast(y_pred, tf.int32)
        mask = self._last_mask
        if mask is None:
            mask = tf.ones_like(y_true, dtype=tf.bool)
        correct = tf.equal(y_true, y_pred)
        correct = tf.logical_and(correct, mask)
        return tf.reduce_sum(tf.cast(correct, tf.float32)) / tf.reduce_sum(tf.cast(mask, tf.float32))
