"""Experimental fixed-target transformer explanation study.

Dataset-specific verified run bundles are required. No cross-model method
agreement or significance claim is made. A separate independent-domain
statistical study must establish comparable sampling units and task labels.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import random

import numpy as np

from data_loader import load_ncbi_disease, load_bc5cdr, load_conll2003
from explainers.saliency_metrics import pairwise_table
from explainers.phenomena import per_sentence_features, bucketize, vocab_from_dataset
from explainers.same_model import TransformerSentence

DATASETS = ("ncbi", "bc5cdr", "conll2003")
METHODS = ("lime", "ig", "attention")
SIGNED = {"lime", "ig"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--checkpoint", action="append", required=True, metavar="DATASET=RUN_DIR",
                   help="Repeat once for every dataset; use verified local transformer run bundles.")
    p.add_argument("--n-sentences", type=int, default=200)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-length", type=int, default=192)
    p.add_argument("--lime-samples", type=int, default=256)
    p.add_argument("--ig-steps", type=int, default=25)
    p.add_argument("--max-failure-rate", type=float, default=0.0)
    args = p.parse_args(argv)
    if (args.n_sentences < 1 or args.max_length < 1 or args.lime_samples < 2
            or args.ig_steps < 2 or not 0 <= args.max_failure_rate <= 1):
        p.error("invalid sample, window, steps or failure-rate setting")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.methods)) != len(args.methods):
        p.error("dataset and method arguments must be unique")
    if len(args.methods) < 2:
        p.error("at least two methods required")
    try:
        args.checkpoints = checkpoint_routes(args.checkpoint, args.datasets)
    except ValueError as exc:
        p.error(str(exc))
    return args


def checkpoint_routes(specs, datasets):
    routes = {}
    for spec in specs:
        key, sep, path = spec.partition("=")
        if not sep or key not in DATASETS or not path or key in routes:
            raise ValueError(f"invalid or duplicate checkpoint mapping: {spec}")
        routes[key] = str(Path(path).resolve())
    if set(routes) != set(datasets):
        raise ValueError("one explicit checkpoint per selected dataset required")
    if len(set(routes.values())) != len(routes):
        raise ValueError("cross-domain checkpoints must use separate dataset-specific bundles")
    return routes


def load_dataset(name):
    return {"ncbi": load_ncbi_disease, "bc5cdr": load_bc5cdr,
            "conll2003": load_conll2003}[name](segment="sentence")


def load_checkpoint(path, dataset, test):
    # Shared provenance verifier supplied by the checkpoint-bundle work (#11).
    from run_artifacts import fingerprint, load_transformer_bundle
    model, tokenizer, manifest = load_transformer_bundle(path, expected_dataset=dataset)
    if fingerprint(test)["sha256"] != manifest["splits"]["test"]["sha256"]:
        raise ValueError("loaded test corpus differs from the verified checkpoint test split")
    return model, tokenizer, manifest


def seed_sample(n_total, n_requested, seed):
    return sorted(random.Random(seed).sample(range(n_total), min(n_total, n_requested)))


def faithfulness_masks(sentence, attribution):
    """Deletion/insertion AUC ranked by absolute attribution strength.

    Fixed token positions and target label are retained through every mask;
    use an unsigned magnitude ranking for comparisons across method families.
    """
    attribution = np.asarray(attribution, dtype=float)
    n = len(sentence.words)
    if attribution.shape != (n,) or not np.isfinite(attribution).all():
        raise ValueError("one finite attribution per word required")
    order = sorted(range(n), key=lambda i: -abs(attribution[i]))
    masks = np.ones((n+1, n), dtype=bool)
    for i, index in enumerate(order, 1):
        masks[i:, index] = False
    deletion = np.asarray(sentence.score_masks(masks), dtype=float)
    insertion = np.asarray(sentence.score_masks(~masks), dtype=float)
    if any(v.shape != (n+1,) or not np.isfinite(v).all() or
           np.any((v < 0) | (v > 1)) for v in (deletion, insertion)):
        raise ValueError("invalid probability curve")
    area = lambda y: float(((y[:-1] + y[1:]) / 2).mean())
    d, i = area(deletion), area(insertion)
    return {"deletion_auc": d, "insertion_auc": i, "gap": i-d,
            "original_probability": float(deletion[0]),
            "baseline_probability": float(deletion[-1])}


def pair_rows(attributions, sentence_id):
    magnitude_rows = pairwise_table({k: [abs(x) for x in v] for k, v in attributions.items()},
                                    sentence_id=sentence_id)
    rows = [r for r in magnitude_rows if r["metric"] not in
            {"sign_agreement", "signed_rank_agreement"}]
    signed_methods = {k: v for k, v in attributions.items() if k in SIGNED}
    rows += [r for r in pairwise_table(signed_methods, sentence_id=sentence_id)
             if r["metric"] in {"sign_agreement", "signed_rank_agreement"}]
    return rows


def summarize(rows, dimensions, measures):
    groups = {}
    for row in rows:
        key = tuple(row[d] for d in dimensions)
        groups.setdefault(key, []).append(row)
    result = []
    for key, group in groups.items():
        out = dict(zip(dimensions, key))
        out["attempted"] = len(group)
        out["scored"] = sum(bool(r.get("valid", True)) for r in group)
        out["failed_or_undefined"] = len(group) - out["scored"]
        for measure in measures:
            vals = [r.get(measure) for r in group if r.get("valid", True)]
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            out[f"mean_{measure}"] = sum(vals)/len(vals) if vals else None
        result.append(out)
    return result


def write_csv(path, rows, columns):
    keys = list(dict.fromkeys([*columns, *(k for r in rows for k in r)]))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run(args, *, checkpoint_loader=load_checkpoint, dataset_loader=load_dataset,
        sentence_factory=TransformerSentence):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    long, faith, coverage, selected = [], [], [], []
    try:
        ref_vocab = vocab_from_dataset(dataset_loader("conll2003")["train"].sentences)
    except (FileNotFoundError, KeyError):
        ref_vocab = None
    manifests = {}
    for ds in args.datasets:
        path = args.checkpoints[ds]
        try:
            splits = dataset_loader(ds)
            test = splits["test"]
            model, tok, manifest = checkpoint_loader(path, ds, test)
            manifests[ds] = manifest
        except Exception as exc:
            coverage.append({"dataset": ds, "model": path, "sentence_id": "",
                             "method": "setup", "status": "failed", "error": str(exc)})
            continue
        ids = seed_sample(len(test.sentences), args.n_sentences, args.seed)
        sents, tags = [test.sentences[i] for i in ids], [test.tags[i] for i in ids]
        features = per_sentence_features(sents, tags, vocab=ref_vocab or set())
        buckets = bucketize(features)
        for j, (original_id, words, gold) in enumerate(zip(ids, sents, tags)):
            base = {"dataset": ds, "model": path, "sentence_id": original_id}
            target_idx = next((i for i, t in enumerate(gold) if t.startswith("B-")), None)
            selected.append({**base, "eligible": target_idx is not None})
            if target_idx is None:
                coverage.append({**base, "method": "", "status": "ineligible",
                                 "error": "no gold entity start"})
                continue
            active_buckets = [b for b, members in buckets.items() if j in members
                              and (ref_vocab is not None or b not in {"high_oov", "low_oov"})]
            try:
                sentence = sentence_factory(model, tok, words, target_idx,
                                            max_length=args.max_length)
                base.update(target_word_idx=target_idx, target_label=sentence.target.label,
                            target_label_id=sentence.target.label_id)
            except Exception as exc:
                for method in args.methods:
                    coverage.append({**base, "method": method, "status": "failed",
                                     "error": str(exc)})
                    for bucket in active_buckets:
                        faith.append({**base, "bucket": bucket, "method": method,
                                      "valid": False, "error": str(exc)})
                failed_vectors = {method: [0.0] * len(words) for method in args.methods}
                for row in pair_rows(failed_vectors, original_id):
                    for bucket in active_buckets:
                        long.append({**row, **base, "bucket": bucket, "valid": False,
                                     "invalid_reason": "fixed_target_setup_failed"})
                continue
            attributions = {}
            for method in args.methods:
                try:
                    v = sentence.explain(method, seed=args.seed, n_samples=args.lime_samples,
                                         n_steps=args.ig_steps)
                    if len(v) != len(words) or not np.isfinite(v).all():
                        raise ValueError("invalid attribution shape/value")
                    scores = faithfulness_masks(sentence, v)
                    attributions[method] = v
                    for bucket in active_buckets:
                        faith.append({**base, "bucket": bucket, "method": method, **scores,
                                      "valid": True})
                    coverage.append({**base, "method": method, "status": "scored", "error": ""})
                except Exception as exc:
                    for bucket in active_buckets:
                        faith.append({**base, "bucket": bucket, "method": method,
                                      "valid": False, "error": str(exc)})
                    coverage.append({**base, "method": method, "status": "failed",
                                     "error": str(exc)})
            comparison_input = {m: attributions.get(m, [0.0] * len(words))
                                for m in args.methods}
            for row in pair_rows(comparison_input, original_id):
                if row["method_a"] not in attributions or row["method_b"] not in attributions:
                    row.update(valid=False, invalid_reason="method_failed", value=float("nan"))
                for bucket in active_buckets:
                    long.append({**row, **base, "bucket": bucket})
    write_csv(out/"disagreement_long.csv", long,
              ["dataset", "model", "sentence_id", "bucket", "method_a", "method_b", "metric", "k", "value"])
    write_csv(out/"disagreement_summary.csv", summarize(long,
              ["dataset", "model", "bucket", "method_a", "method_b", "metric", "k"], ["value"]),
              ["dataset", "model", "bucket", "method_a", "method_b", "metric", "k"])
    write_csv(out/"faithfulness_long.csv", faith,
              ["dataset", "model", "sentence_id", "bucket", "method", "deletion_auc", "insertion_auc", "gap"])
    write_csv(out/"faithfulness_summary.csv", summarize(faith,
              ["dataset", "model", "bucket", "method"], ["deletion_auc", "insertion_auc", "gap"]),
              ["dataset", "model", "bucket", "method"])
    write_csv(out/"coverage.csv", coverage, ["dataset", "model", "sentence_id", "method", "status", "error"])
    write_csv(out/"sampled_sentences.csv", selected, ["dataset", "model", "sentence_id", "eligible"])
    (out/"config.json").write_text(json.dumps({**vars(args), "manifests": manifests,
        "target_protocol": "first gold entity start position; fixed original model argmax label",
        "sign_policy": "unsigned magnitude ranks; signed rank uses original values; attention unsigned",
        "perturbation": "all subtokens of a word replaced with UNK, preserving position",
        "oov_reference_available": ref_vocab is not None,
        "significance": "not implemented; independent-domain study requires separate protocol"},
        indent=2, default=str))
    failed = sum(r["status"] == "failed" for r in coverage)
    scored = sum(r["status"] == "scored" for r in coverage)
    setup_failed = any(r["method"] == "setup" and r["status"] == "failed" for r in coverage)
    print(f"Scored {scored} method attempts; {failed} failed")
    return 2 if setup_failed or not scored or not any(r.get("valid") for r in long) or (
        failed/(failed+scored) > args.max_failure_rate) else 0


def main():
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
