"""Position-dependent LIME-style weighted ridge surrogate for one probability.

Perturbation features are binary word-position masks, not bag-of-words.
All signed coefficients are returned in original token order.
"""
from __future__ import annotations

import numpy as np


def positional_lime(n_words, score_mask, *, seed=42, n_samples=256):
    from sklearn.linear_model import Ridge

    if n_words < 1 or n_samples < 2:
        raise ValueError("nonempty input and at least two samples required")
    rng = np.random.default_rng(seed)
    masks = rng.integers(0, 2, size=(n_samples, n_words)).astype(bool)
    # Anchor original and all-masked input; add each single-word omission.
    masks = np.vstack([np.ones((1, n_words), bool), np.zeros((1, n_words), bool),
                       ~np.eye(n_words, dtype=bool), masks])
    scores = np.asarray(score_mask(masks), dtype=float)
    if scores.shape != (len(masks),) or not np.isfinite(scores).all() or np.any(
            (scores < 0) | (scores > 1)):
        raise ValueError("surrogate requires one finite probability per mask")
    distance = 1 - masks.mean(axis=1)
    weights = np.exp(-(distance / 0.25) ** 2)
    reg = Ridge(alpha=1e-3).fit(masks.astype(float), scores, sample_weight=weights)
    return reg.coef_.tolist()
