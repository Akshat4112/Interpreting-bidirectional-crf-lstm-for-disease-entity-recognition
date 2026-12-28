"""Identify a recovered or retrained frozen official NCBI benchmark bundle.

This offline preflight does not execute inference, fit a model or change the
original report. It writes one local receipt only after validating frozen
inputs/configuration, full artifact binding and saved recognition predictions.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from data_loader import load_iob
from run_artifacts import digest_file, fingerprint, validate_manifest, write_json

REPORT_DIR = Path(__file__).resolve().parents[1] / "docs/benchmarks/ncbi-official-2026-12-27"
REPORT_SHA256 = "390f117fbf03bf7aae87bf01a4ed73ad3d7266acd00795eaf947fb74c4fe3199"
PLAN_SHA256 = "b701c45db20a851063aca22f999acbd88f9052d8a0031097e1b52d60eb393db6"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_report(report_dir=REPORT_DIR):
    report_dir = Path(report_dir)
    results = report_dir / "results.json"
    plan = report_dir / "frozen-execution.json"
    require(digest_file(results) == REPORT_SHA256, "Original report digest mismatch")
    require(digest_file(plan) == PLAN_SHA256, "Original frozen plan digest mismatch")
    result = read_json(results)
    require(result["frozen_plan_sha256"] == PLAN_SHA256 and
            result["protocol"] == read_json(plan), "Original report/plan mismatch")
    return result


def verify_official(official_dir, report):
    datasets = {}
    for split, expected in report["protocol"]["corpus"]["splits"].items():
        path = Path(official_dir) / f"{split}.iob"
        require(digest_file(path) == expected["bio_sha256"], f"{split}: BIO digest mismatch")
        ds = load_iob(str(path), segment="document")
        observed = fingerprint(ds)
        require(observed["sha256"] == report["official_normalized_split_sha256"][split]
                and observed["sequences"] == expected["unique_documents"]
                and observed["tokens"] == expected["tokens"],
                f"{split}: normalized coverage mismatch")
        datasets[split] = ds
    return datasets


def verify_retrained_metadata(manifest, report, datasets):
    kind, seed = manifest["model_kind"], manifest["seed"]
    require(kind in ("bilstm", "bilstm_crf", "transformer") and type(seed) is int
            and seed in report["protocol"]["seeds"], "Unexpected model/seed")
    original = next(row for row in report["models"][kind]["runs"] if row["seed"] == seed)
    require(manifest["code"] == {"commit": report["source_commit"], "working_tree_dirty": False},
            "Training source must be exact frozen clean commit")
    require(set(manifest["splits"]) == set(datasets), "Unexpected split inventory")
    for split, ds in datasets.items():
        observed = manifest["splits"][split]
        expected = fingerprint(ds)
        require(all(observed[key] == expected[key] for key in ("sha256", "sequences", "tokens")),
                f"{split}: manifest split mismatch")
    hp = manifest["hyperparameters"]
    config = report["protocol"]["transformer" if kind == "transformer" else "recurrent"]
    require(all(hp.get(key) == value for key, value in config.items()), "Frozen hyperparameter mismatch")
    # Model serialization paths vary. Label map, tokenizer, and model size do not.
    for key in ("tag2idx", "label2id", "tokenizer_length", "embedding_rows", "requested_revision"):
        if key in original["hyperparameters"]:
            require(hp.get(key) == original["hyperparameters"][key], f"{key}: original model config mismatch")
    for key, version in original["software"].items():
        if key != "platform":
            require(manifest["software"].get(key) == version, f"{key}: package/runtime version mismatch")
    evaluation = manifest["evaluation"]
    for key in ("metric", "selection", "segmentation", "windowing"):
        require(evaluation.get(key) == original["evaluation"].get(key), f"{key}: evaluation config mismatch")
    if kind == "transformer":
        require(evaluation.get("best_checkpoint") and math.isfinite(evaluation.get("best_dev_loss", math.nan)),
                "Missing transformer development selection")
    else:
        losses = evaluation.get("dev_loss", [])
        require(len(losses) == config["epochs"] and all(math.isfinite(x) for x in losses),
                "Invalid development loss history")
        require(evaluation.get("selected_epoch") == min(range(len(losses)), key=losses.__getitem__) + 1,
                "Checkpoint not selected by minimum dev loss")
    return original


def verify_metrics(bundle, gold):
    from Evaluation import evaluate

    metrics = read_json(bundle / "metrics.json")
    prediction = read_json(bundle / "predictions.json")
    pred = prediction["y_pred"]
    require(prediction["y_true"] == gold and len(gold) == len(pred) == 100,
            "Predictions/gold document mismatch")
    require(sum(map(len, gold)) == 24495 and sum(tag == "B-DISEASE" for row in gold for tag in row) == 960,
            "Unexpected held-out gold coverage")
    require(all(len(y) == len(p) and set(p) <= {"B-DISEASE", "I-DISEASE", "O"} for y, p in zip(gold, pred))
            and metrics["test_tokens"] == metrics["predicted_tokens"] == 24495,
            "Prediction coverage or label mismatch")
    computed = evaluate(gold, pred, print_report=False)
    require(all(math.isclose(computed[k], metrics[k], abs_tol=1e-12, rel_tol=0)
                for k in ("precision", "recall", "f1")), "Saved recognition metrics mismatch")
    return {k: float(computed[k]) for k in ("precision", "recall", "f1")}


def recovery_receipt(official, bundle, *, pretrained_safe=None):
    bundle = Path(bundle)
    report = load_report()
    datasets = verify_official(official, report)
    manifest = validate_manifest(bundle, expected_dataset="ncbi")
    original = verify_retrained_metadata(manifest, report, datasets)
    manifest_sha = digest_file(bundle / "manifest.json")
    same = manifest_sha == original["manifest_sha256"]
    if same:
        require(manifest["artifacts"] == original["artifact_sha256"], "Original artifact map mismatch")
    receipt = {"run_kind": "original_frozen_bundle" if same else "retrained_frozen_protocol",
               "frozen_plan_sha256": PLAN_SHA256,
               "model_kind": manifest["model_kind"], "seed": manifest["seed"],
               "run_id": bundle.name, "manifest_sha256": manifest_sha,
               "artifact_sha256": manifest["artifacts"], "source_commit": manifest["code"]["commit"],
               "original_manifest_sha256": original["manifest_sha256"], "manifest_equals_original": same,
               "normalized_split_sha256": report["official_normalized_split_sha256"],
               "metrics": verify_metrics(bundle, datasets["test"].tags)}
    if manifest["model_kind"] == "transformer" and not same:
        require(pretrained_safe is not None, "Retrained transformer requires pinned local pretrained source file")
        digest = digest_file(pretrained_safe)
        require(digest == report["safetensors_conversion"]["converted_sha256"], "Pretrained source digest mismatch")
        receipt["pretrained_source_sha256"] = digest
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--pretrained-safe", type=Path,
                        help="For new transformer runs only: exact verified original converted source model.safetensors")
    parser.add_argument("--out", required=True, type=Path,
                        help="A new receipt path outside Git; refuses overwrite")
    args = parser.parse_args()
    receipt = recovery_receipt(args.official, args.bundle, pretrained_safe=args.pretrained_safe)
    write_json(args.out, receipt)
    print(f"Verified {receipt['model_kind']} seed {receipt['seed']}: {receipt['run_kind']}")


if __name__ == "__main__":
    main()
