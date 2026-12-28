"""Position-dependent LIME-style weighted ridge surrogate for one probability.

Perturbation features are binary word-position masks, not bag-of-words.
All signed coefficients are returned in original token order.
"""
from __future__ import annotations

import numpy as np


def _masks_and_fit(n_words, score_mask, seed, n_samples):
    from sklearn.linear_model import Ridge

    if n_words < 1 or n_samples < 2:
        raise ValueError("nonempty input and at least two samples required")
    rng = np.random.default_rng(seed)
    masks = rng.integers(0, 2, size=(n_samples, n_words)).astype(bool)
    # Anchor original and all-masked input; add each single-word omission.
    masks = np.vstack([np.ones((1, n_words), bool), np.zeros((1, n_words), bool),
                       ~np.eye(n_words, dtype=bool), masks])
    scores = _probabilities(score_mask, masks)
    weights = _weights(masks)
    reg = Ridge(alpha=1e-3).fit(masks.astype(float), scores, sample_weight=weights)
    return masks, scores, weights, reg


def _probabilities(score_mask, masks):
    scores = np.asarray(score_mask(masks), dtype=float)
    if scores.shape != (len(masks),) or not np.isfinite(scores).all() or np.any(
            (scores < 0) | (scores > 1)):
        raise ValueError("surrogate requires one finite probability per mask")
    return scores


def _weights(masks):
    distance = 1 - masks.mean(axis=1)
    return np.exp(-(distance / 0.25) ** 2)


def _fit_metrics(y, prediction, weights):
    mse = np.average((y - prediction)**2, weights=weights)
    variance = np.average((y - np.average(y, weights=weights))**2, weights=weights)
    # A constant response has no defined explained-variance score.
    return float(np.sqrt(mse)), (float(1 - mse / variance) if variance > 1e-15 else None)


def positional_lime(n_words, score_mask, *, seed=42, n_samples=256):
    _, _, _, reg = _masks_and_fit(n_words, score_mask, seed, n_samples)
    return reg.coef_.tolist()


def positional_lime_diagnostics(n_words, score_mask, *, seed=42, n_samples=256,
                                validation_samples=128):
    """Signed coefficients plus weighted fit and disjoint-mask fidelity.

    Validation is sampled with a deterministic independent RNG derived from
    the fit seed, excluding all training masks and duplicates. Short texts
    can exhaust the finite mask space, so validation coverage is explicit;
    RMSE/R² are null if no/constant held-out response. Fit R² is descriptive
    only. This measures local surrogate fit under artificial masking, not
    classifier accuracy or clinical utility.
    """
    if not isinstance(validation_samples, int) or isinstance(validation_samples, bool) or validation_samples < 1:
        raise ValueError("validation_samples must be positive")
    masks, scores, weights, reg = _masks_and_fit(n_words, score_mask, seed, n_samples)
    prediction = reg.predict(masks.astype(float))
    fit_rmse, fit_r2 = _fit_metrics(scores, prediction, weights)
    seen = {row.tobytes() for row in masks}
    rng = np.random.default_rng(np.random.SeedSequence([seed, 21034]))
    val_masks = []
    # Bound rejection sampling even when the binary neighborhood is exhausted.
    for _ in range(validation_samples * 32):
        if len(val_masks) == validation_samples or (n_words < 63 and len(seen) == 2**n_words):
            break
        mask = rng.integers(0, 2, size=n_words).astype(bool)
        key = mask.tobytes()
        if key not in seen:
            seen.add(key)
            val_masks.append(mask)
    rmse, r2 = None, None
    if val_masks:
        val = np.asarray(val_masks)
        y = _probabilities(score_mask, val)
        rmse, r2 = _fit_metrics(y, reg.predict(val.astype(float)), _weights(val))
    return {
        "attributions": reg.coef_.tolist(),
        "surrogate_fit_weighted_rmse": fit_rmse,
        "surrogate_fit_weighted_r2": fit_r2,
        "surrogate_weighted_rmse": rmse,
        "surrogate_weighted_r2": r2,
        "surrogate_validation_count": len(val_masks),
        "surrogate_validation_requested": validation_samples,
        "surrogate_fit_count": len(masks),
        "surrogate_fit_unique_count": len({row.tobytes() for row in masks}),
        "surrogate_original_residual": float(prediction[0] - scores[0]),
        "surrogate_baseline_residual": float(prediction[1] - scores[1]),
    }
