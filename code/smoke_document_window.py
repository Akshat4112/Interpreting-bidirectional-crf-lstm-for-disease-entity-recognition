"""Development-only smoke for exact official document-window explanations.

Checks a frozen original checkpoint; never loads the test corpus or writes
text, weights, or new benchmark results. This is technical preflight, not
an estimate of explanation quality or the final sampled research protocol.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data_loader import load_iob
from explainers.document_window import DocumentWindowIndex
from run_artifacts import digest_file, fingerprint, load_transformer_bundle, write_json

BENCHMARK = Path(__file__).resolve().parents[1] / "docs/benchmarks/ncbi-official-2026-12-27/results.json"
METHODS = ("lime", "ig", "attention")


def require_original_bundle(manifest, checkpoint, dev):
    frozen = json.loads(BENCHMARK.read_text())
    expected = next((r for r in frozen["models"]["transformer"]["runs"]
                     if r["seed"] == manifest["seed"]), None)
    if expected is None:
        raise ValueError("bundle seed not in original frozen benchmark")
    if digest_file(Path(checkpoint) / "manifest.json") != expected["manifest_sha256"]:
        raise ValueError("not the original frozen checkpoint manifest; reproduction needs separate protocol")
    if manifest["artifacts"] != expected["artifact_sha256"]:
        raise ValueError("checkpoint artifact hashes do not match frozen benchmark")
    if fingerprint(dev)["sha256"] != frozen["official_normalized_split_sha256"]["dev"]:
        raise ValueError("dev corpus does not match official frozen development split")
    return expected["manifest_sha256"]


def smoke(index, *, n_documents=2, seed=42, n_samples=256, n_steps=25):
    if index.split != "dev":
        raise ValueError("smoke accepts only development data")
    if n_documents < 1:
        raise ValueError("positive document count required")
    predictions = index.predictions(batch_size=index.manifest["hyperparameters"].get("batch_size", 16))
    # Deterministic first eligible document starts, solely for engineering
    # smoke; final study target selection is defined by issue #30 instead.
    candidates = [(d, next(i for i, t in enumerate(tags) if t.startswith("B-")))
                  for d, tags in enumerate(index.dataset.tags)
                  if any(t.startswith("B-") for t in tags)]
    selected = candidates[:n_documents]
    coverage = []
    for doc, word in selected:
        expected = predictions[doc][word]
        identity = {"document_idx": doc, "word_idx": word, "target_label": expected}
        try:
            context = index.target(doc, word, expected_label=expected)
            identity = context.alignment()
            n = len(context.words)
            prob = np.asarray(context.score_masks(np.ones((1, n), dtype=bool)))
            if prob.shape != (1,) or not np.isfinite(prob).all() or not 0 <= prob[0] <= 1:
                raise ValueError("invalid original target probability")
        except Exception as exc:
            coverage.extend({**identity, "method": method, "status": "failed", "error": str(exc)}
                            for method in METHODS)
            continue
        for method in METHODS:
            try:
                v = np.asarray(context.explain(method, seed=seed, n_samples=n_samples,
                                               n_steps=n_steps), dtype=float)
                if v.shape != (n,) or not np.isfinite(v).all():
                    raise ValueError("one finite attribution per visible word required")
                if method == "attention" and (np.any(v < 0) or v.sum() > 1 + 1e-5):
                    raise ValueError("attention must be unsigned and word sum at most one")
                if context.target.label != expected or not np.allclose(
                        context.score_masks(np.ones((1, n), dtype=bool)), prob,
                        atol=1e-6, rtol=1e-6):
                    raise ValueError("target label or unmasked score changed after explanation")
                coverage.append({**identity, "method": method, "status": "scored",
                                 "visible_attribution_count": n,
                                 "signed": method != "attention"})
            except Exception as exc:
                coverage.append({**identity, "method": method, "status": "failed", "error": str(exc)})
    scored = sum(r["status"] == "scored" for r in coverage)
    failed = sum(r["status"] == "failed" for r in coverage)
    expected = len(selected) * len(METHODS)
    complete = len(selected) == n_documents and scored == expected and not failed
    return {"scope": "dev-only engineering smoke (not research evidence)",
            "split": "dev", "requested_targets": n_documents,
            "eligible_documents": len(candidates), "selected_targets": len(selected),
            "coverage": coverage, "expected_attempts": expected, "scored": scored,
            "failed": failed, "complete": complete,
            "seed": seed, "lime_samples": n_samples, "ig_steps": n_steps,
            "attention_policy": "unsigned, noncausal, not label specific"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="original verified local run directory")
    p.add_argument("--dev", required=True, help="frozen official dev.iob (document blocks)")
    p.add_argument("--out", required=True, help="new local JSON smoke receipt")
    p.add_argument("--n-documents", type=int, default=2)
    args = p.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        p.error("refusing to overwrite existing output")
    try:
        dev = load_iob(args.dev, name="dev", segment="document")
        model, tokenizer, manifest = load_transformer_bundle(args.checkpoint, expected_dataset="ncbi")
        manifest_digest = require_original_bundle(manifest, args.checkpoint, dev)
        idx = DocumentWindowIndex(model, tokenizer, dev, manifest)
        result = smoke(idx, n_documents=args.n_documents)
        result["checkpoint_manifest_sha256"] = manifest_digest
        result["dev_fingerprint"] = fingerprint(dev)["sha256"]
    except Exception as exc:
        # Fail closed but write a receipt for setup failure. Do not silently
        # drop target attempts or pretend unavailable checkpoint data exist.
        result = {"scope": "dev-only engineering smoke", "complete": False,
                  "setup_error": str(exc), "scored": 0, "coverage": []}
    write_json(out, result)
    print(f"Document window smoke: scored {result['scored']}, complete {result['complete']}")
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
