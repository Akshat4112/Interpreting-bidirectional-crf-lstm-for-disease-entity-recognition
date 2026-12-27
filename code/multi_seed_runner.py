"""
Run a model across multiple seeds and report mean +/- std.

Reviewers expect this on every metric in 2026; the original repo
reported a single number from one run.

Example:
    python multi_seed_runner.py --model bilstm --seeds 41 42 43 --epochs 20
    python multi_seed_runner.py --model bilstm_crf --seeds 41 42 43 --epochs 20
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from uuid import uuid4

from data_loader import load_iob
from run_artifacts import write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--segment", choices=["sentence", "document"], default="sentence")
    p.add_argument("--model", choices=["bilstm", "bilstm_crf"], default="bilstm")
    p.add_argument("--train", default="../data/ner-disease/train.iob")
    p.add_argument("--dev", default="../data/ner-disease/dev.iob")
    p.add_argument("--dataset", default="ncbi")
    p.add_argument("--test", default="../data/ner-disease/test.iob")
    p.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-len", type=int, default=114)
    p.add_argument("--vocab-size", type=int, default=5000)
    p.add_argument("--save-dir", default="../models", help="Parent for unique run bundles")
    p.add_argument("--out", default=None, help="Optional new summary path; refuses overwrite")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    from Train import train_and_eval  # local import (TF heavy)

    if args.out and os.path.exists(args.out):
        raise FileExistsError(args.out)
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be distinct")
    train_ds = load_iob(args.train, segment=args.segment)
    dev_ds = load_iob(args.dev, segment=args.segment)
    test_ds = load_iob(args.test, segment=args.segment)

    runs: list[dict] = []
    for s in args.seeds:
        m = train_and_eval(
            train_ds, test_ds, dev_ds=dev_ds, dataset=args.dataset, save_dir=args.save_dir,
            segment=args.segment,
            model_kind=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size, max_len=args.max_len, vocab_size=args.vocab_size,
            seed=s,
        )
        runs.append({k: m[k] for k in ("seed", "precision", "recall", "f1", "run_dir", "manifest_path", "test_tokens", "predicted_tokens")})

    summary = {
        "model": args.model,
        "n_seeds": len(args.seeds),
        "seeds": args.seeds,
        "runs": runs,
    }
    for k in ("precision", "recall", "f1"):
        vals = [r[k] for r in runs]
        summary[f"{k}_mean"] = statistics.fmean(vals)
        summary[f"{k}_std"] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    out = args.out or os.path.join(args.save_dir, f"multiseed-{uuid4().hex}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    write_json(out, summary)
    print(f"Multi-seed summary: {out}")

    print(f"\n=== {args.model}  ({len(args.seeds)} seeds) ===")
    print(f"precision: {summary['precision_mean']:.4f} +/- {summary['precision_std']:.4f}")
    print(f"recall   : {summary['recall_mean']:.4f} +/- {summary['recall_std']:.4f}")
    print(f"f1       : {summary['f1_mean']:.4f} +/- {summary['f1_std']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
