"""Validated, model-agnostic diagnostics for one fixed-target NER probability.

Keeps positions and the target fixed through caller-provided mask scorers.
There is no claim of causal, clinical or cross-domain validity.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Callable, Mapping, Sequence

import numpy as np

from explainers.saliency_metrics import (
    feature_agreement_at_k, rank_agreement_at_k, rank_correlation,
    sign_agreement, signed_rank_agreement_at_k,
)

DEFAULT_SEEDS = (41, 42, 43)
DEFAULT_K = (3, 5, 10)
DEFAULT_BOOTSTRAP_SEED = 20261228
DEFAULT_BOOTSTRAP_DRAWS = 2000


def _vector(values):
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("nonempty finite one-dimensional attribution vector required")
    return v


def _settings(random_seeds, k_values):
    for vals, label, minimum in ((random_seeds, "random seeds", 0), (k_values, "k values", 1)):
        if not vals or len(set(vals)) != len(vals) or any(
            not isinstance(x, int) or isinstance(x, bool) or x < minimum for x in vals
        ):
            raise ValueError(f"{label} must be unique integers >= {minimum}")


def _score(score_masks, masks):
    values = np.asarray(score_masks(masks), dtype=float)
    if values.shape != (len(masks),) or not np.isfinite(values).all() or np.any(
        (values < 0) | (values > 1)
    ):
        raise ValueError("one finite probability in [0,1] per mask required")
    return values


def _curve(n, order, score_masks, k_values):
    order = [int(i) for i in order]
    masks = np.ones((n + 1, n), dtype=bool)
    for i, index in enumerate(order, 1):
        masks[i:, index] = False
    d, ins = _score(score_masks, masks), _score(score_masks, ~masks)
    if not (math.isclose(d[0], ins[-1], abs_tol=1e-6) and
            math.isclose(d[-1], ins[0], abs_tol=1e-6)):
        raise ValueError("inconsistent fixed-target scores at deletion/insertion endpoints")
    auc = lambda curve: float(((curve[:-1] + curve[1:]) / 2).mean())
    da, ia = auc(d), auc(ins)
    return {
        "order": order,
        "deletion_auc": da, "insertion_auc": ia, "gap": ia-da,
        "original_probability": float(d[0]), "baseline_probability": float(d[-1]),
        "score_delta": float(d[0] - d[-1]),
        "deletion_curve": d.tolist(), "insertion_curve": ins.tolist(),
        "top_k": {str(k): {"effective_k": min(k,n),
                          "deletion_drop": float(d[0] - d[min(k,n)]),
                          "insertion_gain": float(ins[min(k,n)] - ins[0])}
                  for k in k_values},
    }


def perturbation_controls(words: Sequence[str], attribution: Sequence[float],
                          score_masks: Callable, *, random_seeds=DEFAULT_SEEDS,
                          k_values=DEFAULT_K, signed=False):
    """Identical-budget all-position UNK masking (or supplied fixed baseline).

    The primary ranking is descending magnitude. Least-important is ascending
    magnitude, and random repeats are complete permutations, all using n+1
    points per curve. For signed methods only, also report descending signed
    attribution (positive evidence before negative). No value clipping or
    target-position dropping. A constant magnitude ranking is flagged; its
    tie-index curves are retained only as diagnostics, not meaningful ranks.
    All mask callbacks must use the same fixed target/input/attention positions.
    """
    random_seeds, k_values = tuple(random_seeds), tuple(k_values)
    _settings(random_seeds, k_values)
    v = _vector(attribution)
    n = len(words)
    if len(v) != n:
        raise ValueError("one attribution per word position required")
    if not signed and np.any(v < 0):
        raise ValueError("unsigned explanation has a negative attribution")
    orders = {"magnitude": sorted(range(n), key=lambda i: -abs(v[i])),
              "least": sorted(range(n), key=lambda i: abs(v[i]))}
    if signed:
        orders["signed_descending"] = sorted(range(n), key=lambda i: -v[i])
    result = {key: _curve(n, order, score_masks, k_values) for key, order in orders.items()}
    random = [{"seed": seed, **_curve(n, np.random.default_rng(seed).permutation(n),
                                     score_masks, k_values)} for seed in random_seeds]
    result["random"] = random
    primary = result["magnitude"]
    for row in [result[key] for key in orders] + random:
        if any(not math.isclose(row[key],primary[key],abs_tol=1e-6) for key in
               ("original_probability", "baseline_probability")):
            raise ValueError("control endpoints differ: fixed target or model changed")
    result["random_mean"] = {
        key: float(np.mean([row[key] for row in random]))
        for key in ("deletion_auc", "insertion_auc", "gap")
    }
    result["random_mean"]["top_k"] = {
        str(k): {"effective_k": min(k,n), **{
            key: float(np.mean([row["top_k"][str(k)][key] for row in random]))
            for key in ("deletion_drop", "insertion_gain")}}
        for k in k_values
    }
    for control in ("least", "random_mean"):
        result[f"advantage_over_{control}"] = {
            "deletion_auc": result[control]["deletion_auc"] - primary["deletion_auc"],
            "insertion_auc": primary["insertion_auc"] - result[control]["insertion_auc"],
            "gap": primary["gap"] - result[control]["gap"],
        }
    return {"word_count": n, "signed": bool(signed),
            "ranking_informative": bool(n > 1 and np.ptp(np.abs(v)) > 0),
            "signed_ranking_informative": bool(signed and n > 1 and np.ptp(v) > 0),
            "curves": result}


def ig_completeness(attribution, original_probability, baseline_probability):
    """IG additive residual (sum attribution minus fixed score difference).

    This is meaningful only when the attribution covers all varying input
    dimensions and the baseline in the IG path is exactly the scored baseline.
    """
    v = _vector(attribution)
    endpoints = [original_probability, baseline_probability]
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in endpoints):
        raise ValueError("IG completeness requires finite probability endpoints")
    total, delta = float(v.sum()), float(original_probability - baseline_probability)
    return {"ig_signed_sum": total, "ig_score_delta": delta,
            "ig_signed_residual": total - delta, "ig_absolute_residual": abs(total - delta)}


def attribution_agreement(first, second, *, signed, k_values=DEFAULT_K):
    """Rank agreement on magnitudes and signs only if both methods signed."""
    a, b = _vector(first), _vector(second)
    if a.shape != b.shape:
        raise ValueError("agreement requires the same position set")
    k_values = tuple(k_values)
    _settings((0,), k_values)
    m1, m2 = np.abs(a), np.abs(b)
    valid = len(a) > 1 and np.ptp(m1) > 0 and np.ptp(m2) > 0
    out = {"magnitude_valid": bool(valid), "magnitude_spearman": None,
           "k_values": {str(k): {"effective_k": min(k,len(a)), "feature_agreement": None,
                                "rank_agreement": None} for k in k_values}}
    if valid:
        out["magnitude_spearman"] = rank_correlation(m1, m2)
        for k in k_values:
            out["k_values"][str(k)].update(
                feature_agreement=feature_agreement_at_k(m1,m2,k),
                rank_agreement=rank_agreement_at_k(m1,m2,k))
    if signed:
        out["sign_agreement"] = sign_agreement(a,b)
        signed_valid = len(a) > 1 and np.ptp(a) > 0 and np.ptp(b) > 0
        out["signed_rank_valid"] = bool(signed_valid)
        for k in k_values:
            out["k_values"][str(k)]["signed_rank_agreement"] = (
                signed_rank_agreement_at_k(a,b,k) if signed_valid else None)
    return out


def seed_stability(attributions: Mapping[int, Sequence[float] | None], *,
                   signed, seeds=DEFAULT_SEEDS, k_values=DEFAULT_K):
    """Pair repeated explainer seeds; missing/failed seeds are never imputed."""
    seeds, k_values = tuple(seeds), tuple(k_values)
    _settings(seeds, k_values)
    if set(attributions) - set(seeds):
        raise ValueError("unexpected explainer seed")
    vectors = {seed: _vector(attributions[seed]) for seed in seeds
               if attributions.get(seed) is not None}
    pairs = []
    for left,right in combinations(seeds, 2):
        row = {"seed_a": left, "seed_b": right}
        if left in vectors and right in vectors:
            row.update(status="scored", **attribution_agreement(vectors[left],vectors[right],
                                                                  signed=signed,k_values=k_values))
        else:
            row.update(status="missing_or_failed")
        pairs.append(row)
    return {"seeds_attempted": len(seeds), "seeds_scored": len(vectors),
            "all_seeds_scored": len(vectors) == len(seeds), "pairs": pairs}


def baseline_comparison(primary, alternate):
    """Diagnostic score/curve changes across two caller-verified baselines.

    Keep target/model/window and explainer algorithm/seed fixed, recompute
    attributions under each baseline and then pass the two control reports.
    Do not silently reinterpret UNK perturbations as in-distribution samples.
    """
    if primary["word_count"] != alternate["word_count"] or primary["signed"] != alternate["signed"]:
        raise ValueError("baseline reports use different position count or sign policy")
    a,b = (x["curves"]["magnitude"] for x in (primary,alternate))
    if not math.isclose(a["original_probability"],b["original_probability"],abs_tol=1e-6):
        raise ValueError("original score differs across baseline runs")
    return {f"change_{k}": b[k]-a[k] for k in (
        "baseline_probability","deletion_auc","insertion_auc","gap")}


def parameter_sanity(reference, randomized, *, signed, k_values=DEFAULT_K):
    """Descriptive ranking agreement after caller-controlled parameter randomization.

    The caller must rerun the same explainer, keeping the original target
    label/position unchanged; randomization applies to a separate disposable
    copy of the model. This function does not modify models or assert a
    passing threshold. No sanity result exists unless that caller runs it.
    """
    return attribution_agreement(reference, randomized, signed=signed, k_values=k_values)


def cluster_bootstrap(observations, *, draws=DEFAULT_BOOTSTRAP_DRAWS,
                      seed=DEFAULT_BOOTSTRAP_SEED, confidence=0.95):
    """Percentile interval, target-weighted mean, resampling whole documents.

    observations: iterable[(document_id, finite_value)] on distinct eligible
    scored targets for one predeclared analysis stratum. Do not pass duplicate
    target rows or pooled independent method/seed attempts. A single scored
    document does not identify a resampling interval. Exploratory, not p-values.
    """
    if not isinstance(draws,int) or isinstance(draws,bool) or draws < 1 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap draws or confidence")
    groups = {}
    for doc, value in observations:
        if not isinstance(doc,str) or not doc or not math.isfinite(value):
            raise ValueError("nonempty document id and finite value required")
        groups.setdefault(doc, []).append(float(value))
    sums = np.array([math.fsum(groups[d]) for d in sorted(groups)])
    counts = np.array([len(groups[d]) for d in sorted(groups)])
    n_docs, n_targets = len(groups), int(counts.sum())
    out = {"n_documents": n_docs, "n_targets": n_targets,
           "mean": float(sums.sum()/n_targets) if n_targets else None,
           "ci_low": None, "ci_high": None, "confidence": confidence,
           "draws": draws, "seed": seed, "inference": "exploratory_unadjusted"}
    if n_docs < 2:
        out["interval_status"] = "insufficient_documents"
        return out
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(draws):
        ids = rng.integers(0,n_docs,n_docs)
        means.append(float(sums[ids].sum()/counts[ids].sum()))
    q = (1-confidence)/2
    low, high = np.quantile(means,[q,1-q])
    out.update(ci_low=float(low),ci_high=float(high),interval_status=(
        "degenerate" if low == high else "scored"))
    return out


STRATUM = ("dataset", "split", "checkpoint_id", "baseline", "bucket", "metric")


def summarize_metric_rows(rows, *, draws=DEFAULT_BOOTSTRAP_DRAWS,
                          seed=DEFAULT_BOOTSTRAP_SEED, confidence=0.95):
    """Aggregate a long table of one scalar per planned target/method/metric.

    Required fields: STRATUM, target_id, document_id, target_label, method,
    status (scored/undefined/failed), value (finite iff scored, else null).
    The planned eligible target frame is the union of per-method target IDs;
    supply every planned attempt including failed/undefined rows to avoid
    omitting completely failed targets. Caller must collapse complete repeated
    explainer seeds to one scalar per target first, never pool them as samples.
    Strata may overlap (buckets), and contrasts are exploratory/unadjusted.
    """
    strata = {}
    # A target is a fixed original prediction of one checkpoint and split;
    # neither the diagnostic metric, bucket nor perturbation baseline may
    # rename its document cluster or change its original target label.
    target_identities = {}
    required_strings = (*STRATUM,"target_id","document_id","target_label","method")
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("metric row must be an object")
        if "status" not in row or "value" not in row:
            raise ValueError("metric row requires explicit status and value")
        for field in required_strings:
            if not isinstance(row.get(field),str) or not row[field]:
                raise ValueError(f"missing/nonempty string required: {field}")
        status, value = row.get("status"), row.get("value")
        if status not in {"scored","undefined","failed"}:
            raise ValueError("bad status")
        if status == "scored":
            if (not isinstance(value,(int,float)) or isinstance(value,bool)
                    or not math.isfinite(value)):
                raise ValueError("scored rows require finite numeric value")
        elif value is not None:
            raise ValueError("non-scored rows must have null value")
        key = tuple(row[k] for k in STRATUM)
        group = strata.setdefault(key,{"targets":{},"methods":{}})
        target = row["target_id"]
        identity = (row["document_id"],row["target_label"])
        identity_key = (row["dataset"], row["split"], row["checkpoint_id"], target)
        if target_identities.setdefault(identity_key, identity) != identity:
            raise ValueError("target identity differs across methods, metrics, buckets or baselines")
        group["targets"][target] = identity
        method = group["methods"].setdefault(row["method"],{})
        if target in method:
            raise ValueError("duplicate target/method metric row")
        method[target] = (status,value)
    summaries, contrasts = [], []
    for key, group in sorted(strata.items()):
        dimensions = dict(zip(STRATUM,key))
        targets, methods = group["targets"],group["methods"]
        values = {method:{target: value for target,(status,value) in records.items()
                          if status=="scored"} for method,records in methods.items()}
        eligible_doc_count = len({doc for doc,_ in targets.values()})
        for method, records in sorted(methods.items()):
            summaries.append({**dimensions,"method":method,"eligible_targets":len(targets),
                              "eligible_documents":eligible_doc_count,"attempted":len(records),
                              "failed":sum(s=="failed" for s,_ in records.values()),
                              "undefined":sum(s=="undefined" for s,_ in records.values()),
                              "missing":len(targets)-len(records),
                              **cluster_bootstrap(((targets[t][0], v) for t,v in values[method].items()),
                                                  draws=draws, seed=seed, confidence=confidence)})
        for left,right in combinations(sorted(methods),2):
            common = sorted(values[left].keys() & values[right].keys())
            contrasts.append({**dimensions,"method_a":left,"method_b":right,
                              "contrast":"method_a_minus_method_b",
                              "eligible_targets":len(targets),"eligible_documents":eligible_doc_count,
                              "attempted_a":len(methods[left]),"attempted_b":len(methods[right]),
                              "scored_a":len(values[left]),"scored_b":len(values[right]),
                              "common_scored":len(common),"not_common_scored":len(targets)-len(common),
                              **cluster_bootstrap(((targets[t][0],values[left][t]-values[right][t]) for t in common),
                                                  draws=draws,seed=seed,confidence=confidence)})
    return {"summaries":summaries,"paired_contrasts":contrasts,
            "multiplicity":"exploratory_unadjusted_no_significance_claim"}
