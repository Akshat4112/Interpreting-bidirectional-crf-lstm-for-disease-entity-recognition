"""Frozen official-NCBI explanation target selection and artifact preflight.

This module does not train models, run explanations or report scores.  A
selection plan is a *local* artifact derived from authorized corpus and
checkpoint predictions.  Do not publish the plan or raw predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from data_loader import load_iob
from run_artifacts import digest_file, fingerprint, validate_manifest, write_json

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/ncbi-explainability-protocol-v1.json"
TAGS = {"O", "B-DISEASE", "I-DISEASE"}
BUCKETS = ("exact_match", "missed_mention", "boundary_error", "false_positive",
           "matched_negative")


def load_protocol(path=MANIFEST):
    p = Path(path)
    protocol = json.loads(p.read_text(encoding="utf-8"))
    # The version is deliberately fixed: change through another explicit,
    # pre-held-out protocol, not an ordinary run-time hyperparameter flag.
    if (protocol["schema_version"] != 1 or
            protocol["protocol_id"] != "ncbi-official-explainability-v1" or
            tuple(protocol["sampling"]["buckets"]) != BUCKETS or
            protocol["sampling"]["split_caps"] != {"dev": 2, "test": 10} or
            protocol["sampling"]["seed"] != 20261228):
        raise ValueError("unsupported or changed frozen explanation protocol")
    report = ROOT / protocol["recognition_reference"]["report"]
    if digest_file(report) != protocol["recognition_reference"]["sha256"]:
        raise ValueError("recognition reference report changed")
    reference = json.loads(report.read_text())
    if (reference["status"] != "complete" or reference["verified_runs"] != 10 or
            reference["source_commit"] != protocol["recognition_reference"]["training_commit"] or
            reference["frozen_plan_sha256"] != protocol["recognition_reference"]["frozen_plan_sha256"]):
        raise ValueError("recognition reference protocol mismatch")
    for split, expected in protocol["corpus"].items():
        old = reference["protocol"]["corpus"]["splits"][split]
        if (expected["archive"] != old["source"] or
                expected["archive_sha256"] != old["source_sha256"] or
                expected["bio_sha256"] != old["bio_sha256"] or
                expected["normalized_sha256"] != reference["official_normalized_split_sha256"][split] or
                expected["documents"] != old["unique_documents"] or
                expected["tokens"] != old["tokens"] or
                expected["mentions"] != old["mentions"] or
                expected["pmid_sha256"] != old["pmid_sha256"]):
            raise ValueError(f"recognition reference corpus mismatch: {split}")
    if set(protocol["models"]) != {"bilstm", "bilstm_crf", "transformer"}:
        raise ValueError("incomplete model inventory")
    for kind, model in protocol["models"].items():
        if model["seeds"] != [41, 42, 43]:
            raise ValueError("incomplete model seed inventory")
        old = reference["models"][kind]["runs"]
        old = [{key: entry[key] for key in ("seed", "manifest_sha256", "artifact_sha256")}
               for entry in old]
        if model["original_runs"] != old:
            raise ValueError(f"original checkpoint receipt mismatch: {kind}")
    return protocol


def strict_spans(tags, *, gold=False):
    """Strict IOB2 disease spans [start,end); return orphan I positions.

    Invalid predicted I tags are not silently normalized into B tags.  Gold
    sequences must be valid; predicted orphans are retained in the original
    prediction labels and reported, but do not constitute a strict span.
    """
    if not tags or any(t not in TAGS for t in tags):
        raise ValueError("missing tags or invalid disease label")
    spans, orphans = [], []
    start = None
    for i, t in enumerate([*tags, "O"]):
        if t != "I-DISEASE":
            if start is not None:
                spans.append((start, i))
            start = i if t == "B-DISEASE" else None
        elif start is None:
            orphans.append(i)
    if gold and orphans:
        raise ValueError("gold BIO contains orphan I-DISEASE")
    return spans, orphans


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _rank(seed, split, bucket, pos):
    doc, word = pos
    identity = f"{seed}|{split}|{bucket}|{doc}|{word}".encode("ascii")
    return hashlib.sha256(identity).hexdigest(), doc, word


def select_targets(split, gold, predictions, *, model_kind, model_seed, protocol=None):
    """Return local deterministic target rows and bucket/coverage counts.

    Gold and predictions must already be aligned to official document words,
    not flattened chunks or subtokens.  Target label is the unchanged original
    decoder output, never the gold label or a perturbation's new prediction.
    Artifact verification is a separate required preflight for real data.
    """
    protocol = load_protocol() if protocol is None else protocol
    spec = protocol["sampling"]
    if split not in spec["split_caps"] or model_kind not in protocol["models"]:
        raise ValueError("use dev or test and one frozen neural model kind")
    if type(model_seed) is not int or model_seed not in protocol["models"][model_kind]["seeds"]:
        raise ValueError("unknown model seed")
    if not gold or len(gold) != len(predictions):
        raise ValueError("missing or misaligned original documents")
    cap, seed = spec["split_caps"][split], spec["seed"]
    candidates = {bucket: set() for bucket in BUCKETS}
    selected = {bucket: set() for bucket in BUCKETS}
    orphan_count = 0
    for doc, (gt, pt) in enumerate(zip(gold, predictions)):
        if len(gt) != len(pt):
            raise ValueError(f"misaligned document {doc}")
        gs, _ = strict_spans(gt, gold=True)
        ps, orphans = strict_spans(pt)
        orphan_count += len(orphans)
        gset, pset = set(gs), set(ps)
        for span in gs:
            if span in pset:
                bucket = "exact_match"
            elif any(_overlaps(span, p) for p in ps):
                bucket = "boundary_error"
            else:
                bucket = "missed_mention"
            candidates[bucket].add((doc, span[0]))
        for span in ps:
            if span not in gset:
                bucket = ("boundary_error" if any(_overlaps(span, g) for g in gs)
                          else "false_positive")
                candidates[bucket].add((doc, span[0]))
    for bucket in BUCKETS[:-1]:
        selected[bucket] = set(sorted(candidates[bucket],
                               key=lambda pos: _rank(seed, split, bucket, pos))[:cap])
    # Match negatives to the selected non-negative documents, not arbitrary
    # unrelated documents.  Spread across documents first, then fill if needed.
    active_docs = {doc for positions in selected.values() for doc, _ in positions}
    neg = "matched_negative"
    for doc in active_docs:
        candidates[neg].update((doc, word) for word, (g, p) in
                               enumerate(zip(gold[doc], predictions[doc])) if g == p == "O")
    ranked = sorted(candidates[neg], key=lambda pos: _rank(seed, split, neg, pos))
    covered = set()
    for pos in ranked:
        if len(selected[neg]) == cap:
            break
        if pos[0] not in covered:
            covered.add(pos[0])
            selected[neg].add(pos)
    for pos in ranked:
        if len(selected[neg]) == cap:
            break
        selected[neg].add(pos)
    rows = []
    for doc, word in sorted(set().union(*selected.values())):
        pos = (doc, word)
        rows.append({"target_id": f"{split}:{doc}:{word}",
                     "split": split, "document_idx": doc, "word_idx": word,
                     "target_label": predictions[doc][word], "gold_label": gold[doc][word],
                     "buckets": [b for b in BUCKETS if pos in candidates[b]],
                     "selected_for": [b for b in BUCKETS if pos in selected[b]]})
    return {"protocol_id": protocol["protocol_id"], "split": split,
            "model_kind": model_kind, "model_seed": model_seed,
            "targets": rows,
            "coverage": {"documents": len(gold), "tokens": sum(map(len, gold)),
                         "orphan_predicted_i_tokens": orphan_count,
                         "candidate_counts": {b: len(candidates[b]) for b in BUCKETS},
                         "selected_counts": {b: len(selected[b]) for b in BUCKETS},
                         "unique_targets": len(rows),
                         "negative_match_documents": len(covered),
                         "empty_buckets": [b for b in BUCKETS if not candidates[b]]}}


def verify_corpus(data_root, archive_root, protocol=None):
    """Verify publisher bytes and exact normalized corpus; no network access."""
    protocol = load_protocol() if protocol is None else protocol
    datasets, receipt = {}, {}
    for split, expected in protocol["corpus"].items():
        archive = Path(archive_root) / expected["archive"]
        bio = Path(data_root) / f"{split}.iob"
        if digest_file(archive) != expected["archive_sha256"]:
            raise ValueError(f"unexpected official archive: {split}")
        if digest_file(bio) != expected["bio_sha256"]:
            raise ValueError(f"unexpected official BIO: {split}")
        ds = load_iob(bio, segment="document")
        fp = fingerprint(ds)
        if (fp["sha256"] != expected["normalized_sha256"] or
                fp["sequences"] != expected["documents"] or fp["tokens"] != expected["tokens"] or
                sum(len(strict_spans(tags, gold=True)[0]) for tags in ds.tags) != expected["mentions"]):
            raise ValueError(f"official normalized corpus mismatch: {split}")
        receipt[split] = {"archive_sha256": expected["archive_sha256"],
                          "bio_sha256": expected["bio_sha256"], **fp}
        datasets[split] = ds
    if len({item["sha256"] for item in receipt.values()}) != len(receipt):
        raise ValueError("identical normalized splits")
    return datasets, receipt


def _verify_frozen_bundle_metadata(manifest, protocol):
    """Check shared identity, document alignment and selection metadata."""
    kind = manifest["model_kind"]
    if kind not in protocol["models"]:
        raise ValueError("unexpected model kind")
    model = protocol["models"][kind]
    reference = next((v for v in model["original_runs"] if v["seed"] == manifest["seed"]), None)
    if reference is None:
        raise ValueError("unfrozen checkpoint seed")
    if set(manifest["splits"]) != set(protocol["corpus"]):
        raise ValueError("unexpected checkpoint split inventory")
    for split, expected in protocol["corpus"].items():
        actual = manifest["splits"].get(split, {})
        if (actual.get("sha256") != expected["normalized_sha256"] or
                actual.get("sequences") != expected["documents"] or
                actual.get("tokens") != expected["tokens"]):
            raise ValueError(f"bundle corpus mismatch: {split}")
    if (manifest["evaluation"].get("selection") != "minimum official dev loss" or
            manifest["evaluation"].get("segmentation") != "document" or
            manifest["evaluation"].get("windowing") != model["windowing"] or
            manifest["code"].get("commit") != protocol["recognition_reference"]["training_commit"] or
            manifest["code"].get("working_tree_dirty") is not False):
        raise ValueError("bundle evaluation/source protocol mismatch")
    return reference


def verify_original_bundle(run_dir, protocol=None):
    """Verify the exact recognition-run bytes, not just self-consistent hashes."""
    protocol = load_protocol() if protocol is None else protocol
    run = Path(run_dir)
    manifest = validate_manifest(run, expected_dataset="ncbi")
    reference = _verify_frozen_bundle_metadata(manifest, protocol)
    actual_digest = digest_file(run / "manifest.json")
    if actual_digest != reference["manifest_sha256"] or manifest["artifacts"] != reference["artifact_sha256"]:
        raise ValueError("bundle differs from original; separate frozen-reproduction receipt required")
    return manifest


def verify_retrained_bundle(run_dir, receipt_path, *, datasets, protocol=None):
    """Verify an explicitly distinct local frozen-protocol recreation.

    This is not the original verification path.  A trusted local execution
    receipt is required; hashes are integrity evidence, not proof of training.
    Caller must acquire the datasets with verify_corpus() (publisher hashes).
    Independently recompute the new recognition result before any explanations.
    """
    from benchmark_report import entity_metrics

    protocol = load_protocol() if protocol is None else protocol
    run = Path(run_dir)
    manifest = validate_manifest(run, expected_dataset="ncbi")
    original = _verify_frozen_bundle_metadata(manifest, protocol)
    receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    actual_digest = digest_file(run / "manifest.json")
    kind, seed = manifest["model_kind"], manifest["seed"]
    split_hashes = {s: v["normalized_sha256"] for s, v in protocol["corpus"].items()}
    expected_receipt = {
        "run_kind": "retrained_frozen_protocol", "run_id": run.name,
        "frozen_plan_sha256": protocol["recognition_reference"]["frozen_plan_sha256"],
        "model_kind": kind, "seed": seed, "manifest_sha256": actual_digest,
        "artifact_sha256": manifest["artifacts"],
        "source_commit": manifest["code"]["commit"],
        "original_manifest_sha256": original["manifest_sha256"],
        "manifest_equals_original": actual_digest == original["manifest_sha256"],
        "normalized_split_sha256": split_hashes,
    }
    if any(receipt.get(k) != v for k, v in expected_receipt.items()):
        raise ValueError("frozen recreation receipt mismatch")
    if type(receipt.get("manifest_equals_original")) is not bool:
        raise ValueError("invalid original-checkpoint equality flag")
    reference = json.loads((ROOT / protocol["recognition_reference"]["report"]).read_text())
    plan = reference["protocol"]
    old = next(row for row in reference["models"][kind]["runs"] if row["seed"] == seed)
    hp = manifest["hyperparameters"]
    fixed = plan["transformer" if kind == "transformer" else "recurrent"]
    if any(hp.get(k) != v for k, v in fixed.items()):
        raise ValueError("recreated training hyperparameters differ from frozen plan")
    # Model label map and dimension constraints must still match the original.
    for name in (("label2id", "tokenizer_length", "embedding_rows") if kind == "transformer"
                 else ("tag2idx",)):
        if hp.get(name) != old["hyperparameters"][name]:
            raise ValueError(f"recreated model metadata differs: {name}")
    if kind == "transformer":
        if (hp.get("requested_revision") != plan["model_source"]["revision"] or
                receipt.get("pretrained_source_sha256") != reference["safetensors_conversion"]["converted_sha256"]):
            raise ValueError("recreated transformer pretrained source mismatch")
        if not str(manifest["evaluation"].get("best_checkpoint", "")).startswith("checkpoint-"):
            raise ValueError("missing development-selected transformer checkpoint")
    else:
        epoch = manifest["evaluation"].get("selected_epoch")
        losses = manifest["evaluation"].get("dev_loss", [])
        if (len(losses) != fixed["epochs"] or type(epoch) is not int or
                not 1 <= epoch <= len(losses) or losses[epoch-1] != min(losses)):
            raise ValueError("recreated checkpoint not selected by minimum dev loss")
    # Compare versions recorded in the source report, except platform string
    # (different hardware is allowed and must be recorded).
    if any(manifest["software"].get(k) != v for k, v in old["software"].items() if k != "platform"):
        raise ValueError("recreated frozen software versions differ")
    if set(datasets) != set(protocol["corpus"]):
        raise ValueError("missing verified official corpus splits")
    for split, ds in datasets.items():
        if fingerprint(ds)["sha256"] != split_hashes[split]:
            raise ValueError(f"recreated corpus differs: {split}")
    stored = json.loads((run / "predictions.json").read_text())
    if stored["y_true"] != datasets["test"].tags:
        raise ValueError("recreated test gold differs from official labels")
    recomputed = entity_metrics(stored["y_true"], stored["y_pred"])
    metrics = json.loads((run / "metrics.json").read_text())
    if metrics.get("test_tokens") != protocol["corpus"]["test"]["tokens"] or metrics.get("predicted_tokens") != metrics["test_tokens"]:
        raise ValueError("recreated test prediction coverage mismatch")
    for name in ("precision", "recall", "f1"):
        val = recomputed[name]
        if (type(receipt.get("metrics", {}).get(name)) not in (int, float) or
                type(metrics.get(name)) not in (int, float) or
                not abs(receipt["metrics"][name] - val) < 1e-12 or
                not abs(metrics[name] - val) < 1e-12):
            raise ValueError(f"recreated recognition metric mismatch: {name}")
    return manifest


def inventory(bundle_root, protocol=None):
    """Read exact expected bundle directories without loading any model."""
    protocol = load_protocol() if protocol is None else protocol
    output = []
    root = Path(bundle_root)
    for kind, model in protocol["models"].items():
        for seed in model["seeds"]:
            candidates = sorted(root.glob(f"{kind}-seed{seed}-*"))
            status, verified, invalid = "missing", [], []
            for run in candidates:
                try:
                    manifest = verify_original_bundle(run, protocol)
                    if (manifest["model_kind"], manifest["seed"]) != (kind, seed):
                        raise ValueError("directory identity mismatch")
                    verified.append(run.name)
                except (ValueError, KeyError, OSError, TypeError) as exc:
                    invalid.append({"run_id": run.name, "reason": str(exc)})
            if len(verified) == 1:
                status = "verified_original"
            elif len(verified) > 1:
                status = "ambiguous"
            elif invalid:
                status = "unverified"
            output.append({"model_kind": kind, "seed": seed, "status": status,
                           "verified_run_ids": verified, "unverified": invalid})
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-root", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New local inventory JSON")
    args = p.parse_args(argv)
    protocol = load_protocol()
    rows = inventory(args.bundle_root, protocol)
    try:
        _, corpus = verify_corpus(args.data_root, args.archives, protocol)
        corpus_status = "verified"
    except (ValueError, OSError, KeyError) as exc:
        corpus = {"error": str(exc)}
        corpus_status = "unverified"
    ready = corpus_status == "verified" and all(row["status"] == "verified_original" for row in rows)
    result = {"protocol_id": protocol["protocol_id"], "protocol_sha256": digest_file(MANIFEST),
              "status": "original_inputs_verified" if ready else "blocked",
              "corpus_status": corpus_status, "corpus": corpus, "bundles": rows,
              "explainability_status": "not_run"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(f"{sum(r['status'] == 'verified_original' for r in rows)}/{len(rows)} exact original bundles verified; corpus {corpus_status}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
