"""Run/restart the fixed recognition checkpoint recreation cohort locally.

This never claims original model identity and never runs explanations. Existing
complete bundles are revalidated rather than silently retrained or selected.
The original clean source checkout and exact dependency snapshots are required.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess

from pathlib import Path
from uuid import uuid4

from checkpoint_recovery import REPORT_DIR, load_report, recovery_receipt, require, verify_official
from run_artifacts import digest_file, write_json

KINDS = ("bilstm", "bilstm_crf", "transformer")
SEEDS = (41, 42, 43)


def verify_runtime(python, snapshot):
    expected = dict(line.split("==", 1) for line in snapshot.read_text().splitlines() if line.strip())
    observed = json.loads(subprocess.check_output([str(python), "-c", """
import importlib.metadata as m, json, platform
print(json.dumps({'python': platform.python_version(), 'packages': {
    p.metadata['Name'].lower().replace('_','-'): p.version for p in m.distributions()}}))
"""], text=True))
    require(observed["python"] == "3.11.18", "Python version differs from frozen executor")
    differences = {k: (v, observed["packages"].get(k.lower().replace("_", "-")))
                   for k, v in expected.items() if observed["packages"].get(k.lower().replace("_", "-")) != v}
    require(not differences, f"Frozen runtime package versions differ: {differences}")
    return observed


def check_source(repo, report):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    require(git("rev-parse", "HEAD") == report["source_commit"] and
            git("rev-parse", "HEAD^{tree}") == report["source_tree"] and
            not git("status", "--porcelain"), "Frozen training checkout must be clean with exact source tree")
    for path, digest in report["protocol"]["lock_sha256"].items():
        require(digest_file(repo / path) == digest, f"Lock digest mismatch: {path}")


def check_pretrained(source, safe, report):
    for name, metadata in report["source_model_file_hashes"].items():
        require(digest_file(source / name) == metadata["sha256"], f"Source model file mismatch: {name}")
        if name != "pytorch_model.bin":
            require(digest_file(safe / name) == metadata["sha256"], f"Safe model config mismatch: {name}")
    require(digest_file(safe / "model.safetensors") == report["safetensors_conversion"]["converted_sha256"],
            "Converted source weight digest mismatch")


def execute(root, repo, official, model, seed, python, pretrained_safe, runtime, report):
    artifacts = root / "artifacts"
    bundles = artifacts / "bundles"
    receipts = artifacts / "receipts"
    attempts = artifacts / "attempts"
    for path in (bundles, receipts, attempts):
        path.mkdir(parents=True, exist_ok=True)
    receipt_path = receipts / f"{model}-seed{seed}.json"
    candidates = sorted(p.parent for p in bundles.glob(f"{model}-seed{seed}-*/manifest.json"))
    require(len(candidates) <= 1, f"Multiple complete candidates for {model}/{seed}; refusing outcome-based selection")
    if candidates:
        candidate = candidates[0]
        receipt = recovery_receipt(official, candidate, pretrained_safe=pretrained_safe / "model.safetensors" if model == "transformer" else None)
        require(receipt["run_kind"] == "retrained_frozen_protocol", "Original bundle is not part of retraining cohort")
        if receipt_path.exists():
            require(json.loads(receipt_path.read_text()) == receipt, "Existing receipt differs from verified bundle")
        else:
            write_json(receipt_path, receipt)
        return receipt
    require(not receipt_path.exists(), "Receipt exists but matching complete bundle missing")
    attempt = attempts / f"{model}-seed{seed}-{uuid4().hex}"
    attempt.mkdir(exist_ok=False)
    env = dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1")
    if model == "transformer":
        # The pinned amendment wrapper imports repo/code relative to its
        # location. Let the caller put the frozen repo exactly at root/repo.
        require(repo == root / "repo", "Transformer wrapper requires root/repo exact checkout")
        source_wrapper = REPORT_DIR / "transformer_memory_safe.py"
        require(digest_file(source_wrapper) == report["runtime_amendment"]["wrapper_sha256"],
                "Frozen runtime wrapper digest mismatch")
        wrapper = root / "transformer_memory_safe.py"
        if not wrapper.exists():
            with wrapper.open("xb") as stream:
                stream.write(source_wrapper.read_bytes())
        require(digest_file(wrapper) == digest_file(source_wrapper), "Existing runtime wrapper differs")
        env.update(HF_HOME=str(root / "hf-cache"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                   OMP_NUM_THREADS="7", MKL_NUM_THREADS="7")
        cmd = [str(python), str(wrapper), "--dataset", "ncbi", "--train", str(official / "train.iob"),
               "--dev", str(official / "dev.iob"), "--test", str(official / "test.iob"), "--segment", "document",
               "--model", str(pretrained_safe), "--revision", report["protocol"]["model_source"]["revision"],
               "--epochs", "4", "--batch-size", "16", "--learning-rate", "3e-5", "--max-length", "192",
               "--seed", str(seed), "--output-dir", str(bundles)]
    else:
        env.update(TF_CPP_MIN_LOG_LEVEL="2", TF_NUM_INTRAOP_THREADS="3", TF_NUM_INTEROP_THREADS="1", OMP_NUM_THREADS="3")
        cmd = [str(python), "code/main_NN.py", "--model", model, "--dataset", "ncbi", "--data-root", str(official),
               "--segment", "document", "--epochs", "20", "--batch-size", "32", "--max-len", "114", "--vocab-size", "5000",
               "--seed", str(seed), "--save-dir", str(bundles), "--out", str(attempt / "summary.json")]
    write_json(attempt / "start.json", {"run_kind": "retrained_frozen_protocol", "model_kind": model,
               "seed": seed, "command": cmd, "runtime": runtime, "source_commit": report["source_commit"],
               "frozen_plan_sha256": report["frozen_plan_sha256"], "started_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
    with (attempt / "training.log").open("xb") as log:
        result = subprocess.run(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
    write_json(attempt / "end.json", {"returncode": result.returncode, "log_sha256": digest_file(attempt / "training.log"),
                                      "ended_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
    require(result.returncode == 0, f"Training failed (attempt preserved: {attempt})")
    candidates = sorted(p.parent for p in bundles.glob(f"{model}-seed{seed}-*/manifest.json"))
    require(len(candidates) == 1, "Expected exactly one completed candidate after training")
    receipt = recovery_receipt(official, candidates[0], pretrained_safe=pretrained_safe / "model.safetensors" if model == "transformer" else None)
    require(receipt["run_kind"] == "retrained_frozen_protocol", "Unexpected original identity in retraining output")
    write_json(receipt_path, receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path, help="Private durable root outside research Git checkout, with frozen repo/ subdirectory")
    p.add_argument("--official", required=True, type=Path)
    p.add_argument("--tf-python", type=Path)
    p.add_argument("--hf-python", type=Path)
    p.add_argument("--models", choices=KINDS, nargs="+", default=KINDS)
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    p.add_argument("--execute", action="store_true", help="Explicitly authorize repeating fixed recognition training/scoring (not explainability)")
    args = p.parse_args()
    root, official = args.root.resolve(), args.official.resolve()
    repo = root / "repo"
    require(not (Path(__file__).resolve().parents[1] == root or Path(__file__).resolve().parents[1] in root.parents), "Private execution root must be outside research Git checkout")
    require(len(set(args.models)) == len(args.models) and len(set(args.seeds)) == len(args.seeds), "Duplicate models/seeds")
    report = load_report()
    for original_name, snapshot in (("tensorflow-environment.txt", "tf-installed.txt"),
                                    ("transformer-environment.txt", "transformers-installed.txt")):
        require(digest_file(REPORT_DIR / snapshot) == report["protocol"]["environment_sha256"][original_name],
                f"Frozen runtime snapshot digest mismatch: {snapshot}")
    check_source(repo, report)
    verify_official(official, report)
    runtime = {}
    if any(model != "transformer" for model in args.models):
        require(args.tf_python is not None, "Missing pinned TensorFlow Python executable")
        runtime["recurrent"] = verify_runtime(args.tf_python.absolute(), REPORT_DIR / "tf-installed.txt")
    if "transformer" in args.models:
        require(args.hf_python is not None, "Missing pinned Transformers Python executable")
        runtime["transformer"] = verify_runtime(args.hf_python.absolute(), REPORT_DIR / "transformers-installed.txt")
        check_pretrained(root / "pretrained", root / "pretrained-safe", report)
    print(f"Verified frozen prerequisites; planned {len(args.models)*len(args.seeds)} run(s).", flush=True)
    if not args.execute:
        print("Preflight only; no training or inference executed.")
        return
    # Keep one executor per cohort to prevent two simultaneous candidate runs.
    import fcntl
    root.mkdir(exist_ok=True, parents=True)
    with (root / "retraining.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for model in args.models:
            for seed in args.seeds:
                python = (args.hf_python if model == "transformer" else args.tf_python).absolute()
                receipt = execute(root, repo, official, model, seed, python, root / "pretrained-safe",
                                  runtime["transformer" if model == "transformer" else "recurrent"], report)
                print(f"Validated {model} seed {seed}: {receipt['manifest_sha256']}", flush=True)


if __name__ == "__main__":
    main()
