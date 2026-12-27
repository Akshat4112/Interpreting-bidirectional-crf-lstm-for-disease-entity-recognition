"""Optional recurrent softmax LIME adapter.

Historical ELI5/GALE code can be found in repository history. CRF decoded tag
IDs are not probabilities and are deliberately rejected by this adapter.
"""
from __future__ import annotations

import numpy as np
from explainers.local_surrogate import positional_lime


def canonical_tag(tag):
    return str(tag).strip().lstrip("|").strip().upper()


class NERExplainerGenerator:
    def __init__(self, model, word2idx, tag2idx, max_len):
        self.model, self.word2idx, self.max_len = model, word2idx, max_len
        self.tag2idx = {canonical_tag(k): v for k, v in tag2idx.items()}
        if len(self.tag2idx) != len(tag2idx):
            raise ValueError("duplicate canonical labels")
        self.idx2tag = {v: k for k, v in self.tag2idx.items()}

    def _predict_position(self, sequences, word_index):
        x = np.full((len(sequences), self.max_len), self.word2idx["PAD"], dtype=int)
        for i, words in enumerate(sequences):
            if not 0 <= word_index < len(words) <= self.max_len:
                raise ValueError("target/window mismatch")
            x[i, :len(words)] = [self.word2idx.get(w, self.word2idx["UNK"]) for w in words]
        p = np.asarray(self.model.predict(x, verbose=0))
        if p.ndim != 3 or p.shape[:2] != x.shape or p.shape[2] != len(self.tag2idx):
            raise ValueError("softmax token probabilities required; decoded CRF IDs unsupported")
        p = p[:, word_index, :]
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1):
            raise ValueError("model output is not normalized probability")
        return p

    def get_predict_function(self, word_index):
        return lambda texts: self._predict_position([t.split() for t in texts], word_index)

    def explain(self, words, target_word_idx, target_tag, *, seed=42, n_samples=256):
        target = self.tag2idx[canonical_tag(target_tag)]
        def score(masks):
            perturbed = [[w if keep else "UNK" for w, keep in zip(words, mask)]
                         for mask in masks]
            return self._predict_position(perturbed, target_word_idx)[:, target]
        return positional_lime(len(words), score, seed=seed, n_samples=n_samples)


def explaination_generator(*args, **kwargs):
    raise NotImplementedError("Use the explicit NERExplainerGenerator with a verified run bundle")
