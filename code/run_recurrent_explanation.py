"""Run a documented development-only recurrent explanation smoke case.

This explicit-target utility is for local validation, not held-out sampling.
The frozen study driver must choose the targets independently; no target or
method selection based on held-out results is allowed here.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from data_loader import load_ncbi_disease, load_bc5cdr
from explainers.recurrent import RecurrentWindow, load_verified_recurrent
from run_artifacts import digest_file, write_json


def run_dev_smoke(run_dir, dataset, splits, document_idx, word_idx, out, *,
                  methods=("lime", "ig"), seed=42, n_samples=256, n_steps=25):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if tuple(sorted(methods)) != tuple(sorted(set(methods))) or not methods:
        raise ValueError("nonempty and unique methods required")
    receipt = {"dataset": dataset, "split": "dev", "document_idx": document_idx,
               "word_idx": word_idx, "seed": seed, "lime_samples": n_samples,
               "ig_steps": n_steps, "methods": []}
    try:
        model, encoder, manifest = load_verified_recurrent(run_dir, dataset, splits, split="dev")
        receipt.update(model_kind=manifest["model_kind"], model_seed=manifest["seed"],
                       manifest_sha256=digest_file(Path(run_dir)/"manifest.json"),
                       checkpoint_sha256=manifest["artifacts"]["model.keras"],
                       encoder_sha256=manifest["artifacts"]["encoder.json"],
                       split_sha256=manifest["splits"]["dev"]["sha256"])
        ds = splits["dev"]
        if not 0 <= document_idx < len(ds.sentences):
            raise ValueError("document index outside development set")
        window = RecurrentWindow(model, encoder, ds.sentences[document_idx], word_idx)
        receipt.update(window_start=window.start, window_stop=window.stop,
                       target_label=window.target.label, target_label_id=window.target.label_id,
                       target_gold_label=ds.tags[document_idx][word_idx],
                       score_semantics=window.score_semantics)
    except Exception as exc:
        for method in methods:
            receipt["methods"].append({"method": method, "status": "failed", "stage": "setup",
                                        "error": f"{type(exc).__name__}: {exc}"})
    else:
        for method in methods:
            try:
                values = window.explain(method, seed=seed, n_samples=n_samples, n_steps=n_steps)
                if len(values) != window.stop - window.start or not all(math.isfinite(v) for v in values):
                    raise ValueError("attribution not aligned to window or nonfinite")
                receipt["methods"].append({"method": method, "status": "scored",
                                           "attributions": [{"word_idx": idx, "value": float(value)}
                                                            for idx, value in enumerate(values, window.start)],
                                           "diagnostics": window.diagnostics[method]})
            except Exception as exc:
                receipt["methods"].append({"method": method, "status": "failed", "stage": "explanation",
                                            "error": f"{type(exc).__name__}: {exc}"})
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, receipt)
    return 0 if all(m["status"] == "scored" for m in receipt["methods"]) else 2


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="trusted local run bundle directory")
    p.add_argument("--dataset", choices=["ncbi", "bc5cdr"], default="ncbi")
    p.add_argument("--data-root", required=True, help="normalized document-level split files")
    p.add_argument("--document-idx", type=int, required=True)
    p.add_argument("--word-idx", type=int, required=True)
    p.add_argument("--out", required=True, help="new local JSON smoke receipt")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lime-samples", type=int, default=256)
    p.add_argument("--ig-steps", type=int, default=25)
    args = p.parse_args(argv)
    if args.document_idx < 0 or args.word_idx < 0 or args.lime_samples < 2 or args.ig_steps < 2:
        p.error("invalid target or sample/step count")
    loader = load_ncbi_disease if args.dataset == "ncbi" else load_bc5cdr
    return run_dev_smoke(args.checkpoint, args.dataset, loader(args.data_root, segment="document"),
                         args.document_idx, args.word_idx, args.out,
                         seed=args.seed, n_samples=args.lime_samples, n_steps=args.ig_steps)


if __name__ == "__main__":
    raise SystemExit(main())
