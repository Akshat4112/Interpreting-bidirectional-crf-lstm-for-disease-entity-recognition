"""Independent arithmetic and same-mask consistency audit of local controls.

The ordered score sequences remain local; no model, corpus or tokenizer is
loaded. Matching hashes and overlapping mask values do not authenticate the
underlying inference or prove that a reported probability is correct.
"""
from __future__ import annotations

import math
import numpy as np


REPORT_FIELDS = {"word_count", "signed", "ranking_informative",
                 "signed_ranking_informative", "curves"}
CURVE_FIELDS = {"order", "deletion_auc", "insertion_auc", "gap", "original_probability",
                "baseline_probability", "score_delta", "deletion_curve", "insertion_curve", "top_k"}
AREA_FIELDS = ("deletion_auc", "insertion_auc", "gap")
TOP_FIELDS = ("deletion_drop", "insertion_gain")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _metric(value, expected):
    if not _number(value) or not math.isclose(value, expected, abs_tol=1e-9, rel_tol=1e-9):
        raise ValueError("control metric differs from independently recomputed value")


def _probability(value):
    return _number(value) and 0 <= value <= 1


def _fields(row, expected):
    if type(row) is not dict or set(row) != set(expected):
        raise ValueError("unexpected control receipt fields")


def _remember(scores, mask, score):
    # Repeated masks in a single invocation were cached; a resumed invocation
    # may rescore on the same checkpoint, so retain the protocol's endpoint
    # tolerance here rather than requiring identical floating-point bytes.
    if mask in scores and not math.isclose(scores[mask], score, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("same fixed-target mask has inconsistent probabilities")
    scores.setdefault(mask, score)


def verify_control_receipt(report, attribution, *, signed, original=None, baseline=None,
                           random_seeds=(41, 42, 43), k_values=(3, 5, 10), shared_scores=None):
    """Check all saved curve fields, frozen orders and overlapping kept masks.

    Use a separately scoped shared_scores map for a single exact target/window/
    label/checkpoint across methods. This routine derives the mask bitset at
    every point from the stored permutation, checks the permutation against
    the attribution and frozen RNG seed, and validates repeated mask scores.
    It does not rerun inference; private target receipts and external artifact
    authentication remain necessary.
    """
    if (type(attribution) not in (list, tuple) or not attribution
            or not all(_number(v) for v in attribution) or type(signed) is not bool
            or not signed and any(v < 0 for v in attribution)):
        raise ValueError("invalid control attribution vector/sign policy")
    n = len(attribution)
    random_seeds, k_values = tuple(random_seeds), tuple(k_values)
    for values, minimum in ((random_seeds, 0), (k_values, 1)):
        if not values or len(set(values)) != len(values) or any(
                type(v) is not int or v < minimum for v in values):
            raise ValueError("invalid control seed or top-k settings")
    _fields(report, REPORT_FIELDS)
    if type(report["word_count"]) is not int or report["word_count"] != n or report["signed"] is not signed:
        raise ValueError("invalid control word count/sign policy")
    magnitudes = list(map(abs, attribution))
    informative = n > 1 and max(magnitudes) > min(magnitudes)
    signed_informative = signed and n > 1 and max(attribution) > min(attribution)
    if report["ranking_informative"] is not informative or report["signed_ranking_informative"] is not signed_informative:
        raise ValueError("control ranking information flag disagrees with attribution vector")

    orders = {
        "magnitude": sorted(range(n), key=lambda i: (-magnitudes[i], i)),
        "least": sorted(range(n), key=lambda i: (magnitudes[i], i)),
    }
    if signed:
        orders["signed_descending"] = sorted(range(n), key=lambda i: (-attribution[i], i))
    curves = report["curves"]
    _fields(curves, set(orders) | {"random", "random_mean", "advantage_over_least",
                                  "advantage_over_random_mean"})
    random = curves["random"]
    if type(random) is not list or len(random) != len(random_seeds):
        raise ValueError("missing frozen random ranking controls")
    # Independent reference ordering; NumPy default_rng and the fixed seed
    # are part of the frozen software/configuration identity.
    random_orders = [np.random.default_rng(s).permutation(n).tolist() for s in random_seeds]
    primary = curves["magnitude"]
    if type(primary) is not dict:
        raise ValueError("missing magnitude primary control")
    original = primary.get("original_probability") if original is None else original
    baseline = primary.get("baseline_probability") if baseline is None else baseline
    if not (_probability(original) and _probability(baseline)):
        raise ValueError("invalid control endpoint probabilities")
    full = (1 << n) - 1
    scores = {}
    derived = {}
    random_metrics = []
    items = [(key, curves[key], expected, None) for key, expected in orders.items()]
    items += [("random", row, order, seed) for row, order, seed in zip(random, random_orders, random_seeds)]
    for label, curve, expected_order, seed in items:
        _fields(curve, CURVE_FIELDS | ({"seed"} if seed is not None else set()))
        if seed is not None and (type(curve["seed"]) is not int or curve["seed"] != seed):
            raise ValueError("random controls do not match frozen seed order")
        order = curve["order"]
        if (type(order) is not list or any(type(i) is not int for i in order)
                or order != expected_order):
            raise ValueError("control order differs from frozen ranking or random seed")
        deletion, insertion = curve["deletion_curve"], curve["insertion_curve"]
        if (type(deletion) is not list or type(insertion) is not list or
                len(deletion) != n+1 or len(insertion) != n+1 or
                not all(_probability(v) for v in deletion + insertion)):
            raise ValueError("invalid control probability curve")
        for actual, expected in ((deletion[0], original), (deletion[-1], baseline),
                                 (insertion[0], baseline), (insertion[-1], original)):
            if not math.isclose(actual, expected, abs_tol=1e-6, rel_tol=1e-6):
                raise ValueError("inconsistent fixed-target endpoints")
        mask = full
        for step in range(n+1):
            _remember(scores, mask, deletion[step])
            _remember(scores, full ^ mask, insertion[step])
            if step < n:
                mask &= ~(1 << order[step])
        da = math.fsum((a+b)/2 for a, b in zip(deletion, deletion[1:])) / n
        ia = math.fsum((a+b)/2 for a, b in zip(insertion, insertion[1:])) / n
        computed = {"deletion_auc": da, "insertion_auc": ia, "gap": ia-da,
                    "original_probability": deletion[0], "baseline_probability": deletion[-1],
                    "score_delta": deletion[0] - deletion[-1]}
        for key, expected in computed.items():
            _metric(curve[key], expected)
        _fields(curve["top_k"], {str(k) for k in k_values})
        top = {}
        for k in k_values:
            k_eff = min(k, n)
            actual = curve["top_k"][str(k)]
            _fields(actual, {"effective_k", *TOP_FIELDS})
            if type(actual["effective_k"]) is not int or actual["effective_k"] != k_eff:
                raise ValueError("control effective k disagrees with frozen budget")
            expected = {"effective_k": k_eff, "deletion_drop": deletion[0]-deletion[k_eff],
                        "insertion_gain": insertion[k_eff]-insertion[0]}
            for key in TOP_FIELDS:
                _metric(actual[key], expected[key])
            top[str(k)] = expected
        computed["top_k"] = top
        if seed is None:
            derived[label] = computed
        else:
            random_metrics.append(computed)
    mean = {key: math.fsum(row[key] for row in random_metrics)/len(random_metrics) for key in AREA_FIELDS}
    stored_mean = curves["random_mean"]
    _fields(stored_mean, {*AREA_FIELDS, "top_k"})
    for key in AREA_FIELDS:
        _metric(stored_mean[key], mean[key])
    _fields(stored_mean["top_k"], {str(k) for k in k_values})
    for k in k_values:
        actual = stored_mean["top_k"][str(k)]
        _fields(actual, {"effective_k", *TOP_FIELDS})
        if type(actual["effective_k"]) is not int or actual["effective_k"] != min(k, n):
            raise ValueError("random mean effective k disagrees with frozen budget")
        for key in TOP_FIELDS:
            _metric(actual[key], math.fsum(row["top_k"][str(k)][key] for row in random_metrics)/len(random_metrics))
    primary = derived["magnitude"]
    for label, control in (("least", derived["least"]), ("random_mean", mean)):
        row = curves[f"advantage_over_{label}"]
        _fields(row, set(AREA_FIELDS))
        _metric(row["deletion_auc"], control["deletion_auc"]-primary["deletion_auc"])
        _metric(row["insertion_auc"], primary["insertion_auc"]-control["insertion_auc"])
        _metric(row["gap"], primary["gap"]-control["gap"])
    if shared_scores is not None:
        if type(shared_scores) is not dict:
            raise ValueError("shared fixed-target mask score map must be a dict")
        # No partial state mutation on a malformed receipt.
        merged = dict(shared_scores)
        for mask, score in scores.items():
            _remember(merged, mask, score)
        shared_scores.update(merged)
    return scores
