"""Resumable official NCBI explanation study, one checkpoint per invocation.

Development is default. Held-out inference requires a complete all-nine-model
seed development gate and an immutable freeze file produced by `freeze-test`.
Raw corpus and per-target receipts remain local; no training or download here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
from pathlib import Path
import math
import os
import tempfile
import time
from uuid import uuid4

import numpy as np

from explanation_protocol import (MANIFEST, load_protocol, select_targets, verify_corpus,
                                  verify_original_bundle, verify_retrained_bundle)
from run_artifacts import digest_file, fingerprint, software_versions
from explainers.local_surrogate import positional_lime_diagnostics
from explainers.quality_controls import (perturbation_controls, ig_completeness,
                                         attribution_agreement, seed_stability)

ROOT = Path(__file__).resolve().parents[1]
# Hash the scientific entry points too, not the entire git tree: adding an
# unrelated README must not invalidate an otherwise identical run. Changes to
# inference, alignment, selection, scoring and interpretation are new runs.
BOUND_FILES = (
    "code/run_frozen_explanation_study.py", "code/explanation_protocol.py",
    "code/run_artifacts.py", "code/data_loader.py", "code/Train.py",
    "code/crf_layer.py", "code/train_biobert.py", "code/checkpoint_recovery.py",
    "code/Evaluation.py", "code/benchmark_report.py",
    "requirements/locks/tensorflow-py311-linux.txt",
    "requirements/locks/transformers-py311-linux.txt",
    "docs/benchmarks/ncbi-official-2026-12-27/results.json",
    "code/explainers/recurrent.py", "code/explainers/document_window.py",
    "code/explainers/same_model.py", "code/explainers/local_surrogate.py",
    "code/explainers/quality_controls.py", "code/explainers/saliency_metrics.py",
    "docs/ncbi-explainability-protocol-v1.json", "docs/explanation-quality-config.json",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomically_create(path, data, *, require_same=False):
    """Publish fully flushed bytes once. No torn final file, no overwrite.

    Atomic link uses the same directory/filesystem. A crash before link may
    leave an uncommitted .part file; final path is the only resume marker.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if require_same and path.read_bytes() == data:
            return
        raise ValueError(f"immutable file differs or already exists: {path.name}")
    fd, temp = tempfile.mkstemp(prefix=".part-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            if not require_same or path.read_bytes() != data:
                raise
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(temp)


def immutable_json(path, value):
    atomically_create(path, canonical(value)+b"\n", require_same=True)


def jsonl(rows):
    return b"".join(canonical(row)+b"\n" for row in rows)


@contextmanager
def exclusive_checkpoint_lock(directory):
    """Linux/macOS advisory lock, automatically released after termination."""
    import fcntl
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"run.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another worker owns this checkpoint") from exc
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def engine_config(protocol, corpus_receipt):
    # Names in fingerprints are display-only; bind byte hashes/coverage.
    return {"schema_version": 1, "protocol_id": protocol["protocol_id"],
            "protocol_sha256": digest_file(MANIFEST),
            "code_sha256": {path: digest_file(ROOT/path) for path in BOUND_FILES},
            "corpus": {name: {k: v for k, v in fp.items() if k != "name"}
                       for name, fp in corpus_receipt.items()},
            "scope": "official_ncbi_frozen_explanation_study"}


def explanation_runtime():
    runtime=software_versions()
    for name in ("captum","scipy","joblib","threadpoolctl","pandas","matplotlib","safetensors"):
        try: runtime[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    return runtime


def model_key(kind, seed, protocol):
    if kind not in protocol["models"] or type(seed) is not int or seed not in protocol["models"][kind]["seeds"]:
        raise ValueError("unexpected model kind or seed")
    return f"{kind}-seed{seed}"


def model_keys(protocol):
    return [model_key(kind, s, protocol) for kind, row in sorted(protocol["models"].items())
            for s in row["seeds"]]


def verify_checkpoint(checkpoint, recreation_receipt, datasets, protocol, config):
    checkpoint = Path(checkpoint).resolve()
    if recreation_receipt is None:
        manifest = verify_original_bundle(checkpoint, protocol)
        origin, receipt_path, receipt_sha = "original", None, None
    else:
        receipt_path = Path(recreation_receipt).resolve()
        manifest = verify_retrained_bundle(checkpoint, receipt_path, datasets=datasets,
                                            protocol=protocol)
        origin, receipt_sha = "retrained_frozen_protocol", digest_file(receipt_path)
    key = model_key(manifest["model_kind"], manifest["seed"], protocol)
    ref = next(x for x in protocol["models"][manifest["model_kind"]]["original_runs"]
               if x["seed"] == manifest["seed"])
    binding = {"key": key, "model_kind": manifest["model_kind"], "model_seed": manifest["seed"],
               "checkpoint_id": digest_file(checkpoint/"manifest.json"),
               "artifacts": manifest["artifacts"], "origin": origin,
               "original_checkpoint_id": ref["manifest_sha256"],
               "recreation_receipt_sha256": receipt_sha,
               "config_id": identity(config)}
    # Local-only routing paths, never part of public metric exports. Bind to
    # the exact bytes above; only a verified local model can be registered.
    registration = {**binding, "checkpoint": str(checkpoint),
                    "recreation_receipt": str(receipt_path) if receipt_path else None}
    return manifest, registration


def expected_methods(kind, protocol):
    # Use one deterministic slot for IG/attention; seed 42 is merely a stable
    # identifier, never three independent observations from the same method.
    methods = [("lime", seed) for seed in protocol["explainers"]["lime"]["seeds"]]
    methods.append(("ig", protocol["evaluation"]["primary_lime_seed"]))
    if kind == "transformer":
        methods.append(("attention", protocol["evaluation"]["primary_lime_seed"]))
    return methods


def build_plan(registration, split, dataset, predictions, protocol):
    selected = select_targets(split, dataset.tags, predictions,
                              model_kind=registration["model_kind"],
                              model_seed=registration["model_seed"], protocol=protocol)
    plan = {**selected, "config_id": registration["config_id"],
            "checkpoint_id": registration["checkpoint_id"], "origin": registration["origin"],
            "split_sha256": fingerprint(dataset)["sha256"],
            "prediction_sha256": identity(predictions),
            "expected_methods": [list(m) for m in expected_methods(registration["model_kind"], protocol)]}
    return plan


def attempt_key(target_id, method, seed):
    return identity([target_id, method, seed])


def expected_records(plan):
    targets = plan["targets"]
    if len({t["target_id"] for t in targets}) != len(targets):
        raise ValueError("duplicate target identity in frozen plan")
    return {attempt_key(t["target_id"], method, seed): (t, method, seed)
            for t in targets for method, seed in plan["expected_methods"]}


def common_record(plan, target, method, seed):
    return {"dataset": "ncbi", "split": plan["split"],
            "checkpoint_id": plan["checkpoint_id"], "config_id": plan["config_id"],
            "plan_id": identity(plan), "model_kind": plan["model_kind"],
            "model_seed": plan["model_seed"], "origin": plan["origin"],
            "target_id": target["target_id"], "document_idx": target["document_idx"],
            "document_id": f"{plan['split']}:{target['document_idx']}",
            "word_idx": target["word_idx"], "target_label": target["target_label"],
            "gold_label": target["gold_label"], "selected_for": target["selected_for"],
            "buckets": target["buckets"], "method": method, "seed": seed,
            "deterministic_method": method != "lime", "baseline": "UNK",
            "attempt_id": attempt_key(target["target_id"], method, seed)}


def record_with_digest(row):
    return {**row, "record_sha256": identity(row)}


def finite_number(x):
    return type(x) in (int,float) and math.isfinite(x)


def probability(x):
    return finite_number(x) and 0 <= x <= 1


def close(a,b,tol=1e-6):
    return finite_number(a) and finite_number(b) and math.isclose(a,b,abs_tol=tol,rel_tol=tol)


def validate_controls(controls, n, signed, original, baseline):
    if controls.get("word_count")!=n or controls.get("signed") is not signed:
        raise ValueError("control word count/sign policy differs")
    if type(controls.get("ranking_informative")) is not bool:
        raise ValueError("invalid ranking-informative flag")
    curves=controls.get("curves",{})
    keys=["magnitude","least"] + (["signed_descending"] if signed else [])
    if not signed and "signed_descending" in curves:
        raise ValueError("unsigned method has signed control")
    random=curves.get("random",[])
    if [r.get("seed") for r in random]!=[41,42,43]:
        raise ValueError("missing frozen random ranking controls")
    for r in [curves.get(k,{}) for k in keys]+random:
        d,i=r.get("deletion_curve",[]),r.get("insertion_curve",[])
        if (len(d)!=n+1 or len(i)!=n+1 or not all(probability(v) for v in d+i)
                or not(close(d[0],original) and close(d[-1],baseline)
                       and close(i[0],baseline) and close(i[-1],original))):
            raise ValueError("control probability curve or endpoints invalid")
        da=sum((a+b)/2 for a,b in zip(d,d[1:]))/n
        ia=sum((a+b)/2 for a,b in zip(i,i[1:]))/n
        if not(close(r.get("deletion_auc"),da) and close(r.get("insertion_auc"),ia)
               and close(r.get("gap"),ia-da)
               and close(r.get("original_probability"),original)
               and close(r.get("baseline_probability"),baseline)):
            raise ValueError("control summary differs from curve")
        for k in (3,5,10):
            top=r.get("top_k",{}).get(str(k),{}); idx=min(k,n)
            if (top.get("effective_k")!=idx or not close(top.get("deletion_drop"),d[0]-d[idx])
                    or not close(top.get("insertion_gain"),i[idx]-i[0])):
                raise ValueError("control top-k summary differs from curve")
    for field in ("deletion_auc","insertion_auc","gap"):
        mean=sum(r[field] for r in random)/3
        if not close(curves.get("random_mean",{}).get(field),mean):
            raise ValueError("random control aggregate differs from frozen repeats")


def validate_diagnostics(row,method,values,original,baseline):
    diag=row["diagnostics"]
    if method=="lime":
        for field in ("surrogate_fit_weighted_rmse","surrogate_fit_weighted_r2",
                      "surrogate_weighted_rmse","surrogate_weighted_r2",
                      "surrogate_original_residual","surrogate_baseline_residual"):
            if field not in diag or (diag[field] is not None and not finite_number(diag[field])):
                raise ValueError("missing/nonfinite LIME fidelity diagnostic")
        if (diag.get("surrogate_fit_count")!=256+len(values)+2 or
                type(diag.get("surrogate_validation_count")) is not int or
                not 0<=diag["surrogate_validation_count"]<=128 or
                (diag["surrogate_validation_count"]==0 and diag["surrogate_weighted_rmse"] is not None) or
                (diag["surrogate_validation_count"]>0 and not finite_number(diag["surrogate_weighted_rmse"]))):
            raise ValueError("LIME fit/validation budget differs from frozen protocol")
    elif method=="ig":
        expected=ig_completeness(values,original,baseline)
        if diag.get("ig_steps")!=25 or any(not close(diag.get(k),v) for k,v in expected.items()):
            raise ValueError("IG completeness diagnostic inconsistent with endpoint/attribution")
    elif method=="attention":
        if diag.get("label_specific") is not False:
            raise ValueError("attention must be label-unspecific")


def validate_attempt(row, plan, target, method, seed):
    base = common_record(plan, target, method, seed)
    if any(row.get(k) != v for k, v in base.items()):
        raise ValueError("attempt does not belong to exact frozen target/method/seed")
    if row.get("record_sha256") != identity({k: v for k, v in row.items() if k != "record_sha256"}):
        raise ValueError("attempt digest mismatch")
    elapsed = row.get("elapsed_seconds")
    if (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0):
        raise ValueError("invalid attempt elapsed time")
    if row.get("status") == "failed":
        if any(row.get(k) is not None for k in ("attributions","diagnostics","controls")) or not row.get("error"):
            raise ValueError("failed attempt must explicitly omit attributions and report error")
        return
    if row.get("status") != "scored":
        raise ValueError("unexpected attempt status")
    positions, values = row.get("word_positions"), row.get("attributions")
    local = row.get("target_local_idx")
    if (not isinstance(positions, list) or not positions or any(type(p) is not int or p < 0 for p in positions)
            or positions != sorted(set(positions)) or type(local) is not int or not 0 <= local < len(positions)
            or positions[local] != target["word_idx"] or not isinstance(values, list)
            or len(values) != len(positions) or any(type(v) not in (int,float) or not math.isfinite(v) for v in values)):
        raise ValueError("attempt has invalid attribution/document alignment")
    alignment=row.get("alignment")
    if not isinstance(alignment,dict):
        raise ValueError("missing canonical alignment metadata")
    if plan["model_kind"]=="transformer":
        if (alignment.get("document_word_indices")!=positions or
                not set(alignment.get("partial_word_indices",[])).issubset(positions)):
            raise ValueError("transformer visible word mapping differs from alignment")
    elif positions!=list(range(alignment.get("window_start",-1),alignment.get("window_stop",-1))):
        raise ValueError("recurrent exact chunk bounds differ from visible positions")
    if method == "attention" and (any(v < 0 for v in values) or sum(values) > 1+1e-5):
        raise ValueError("invalid unsigned attention attribution")
    if not isinstance(row.get("diagnostics"), dict):
        raise ValueError("missing method diagnostics")
    is_primary = method != "lime" or seed == 42
    if is_primary and not isinstance(row.get("controls"), dict):
        raise ValueError("missing primary method faithfulness controls")
    if not is_primary and row.get("controls") is not None:
        raise ValueError("unexpected control run for secondary LIME repeat")
    original,baseline=row.get("original_probability"),row.get("baseline_probability")
    if not (probability(original) and probability(baseline)) or type(row.get("target_label_id")) is not int:
        raise ValueError("invalid fixed target endpoint scores or label ID")
    validate_diagnostics(row,method,values,original,baseline)
    if is_primary: validate_controls(row["controls"],len(values),method!="attention",original,baseline)
    if row.get("signed") is not (method != "attention"):
        raise ValueError("method sign policy differs from frozen protocol")


class CachedMaskScorer:
    """Avoid recomputing identical fixed-target masks across primary methods.

    No approximation or cross-target cache: every novel binary mask is scored
    by the actual checkpoint, and all methods share precisely the same target.
    """
    def __init__(self, window):
        self.window, self.cache = window, {}

    def __call__(self, masks):
        arr = np.asarray(masks)
        if (arr.ndim != 2 or arr.shape[1] != len(self.window.words) or not len(arr)
                or not np.isin(arr, [0,1]).all()):
            raise ValueError("invalid mask batch")
        arr = arr.astype(bool)
        keys = [r.tobytes() for r in arr]
        new = {key: arr[i] for i,key in enumerate(keys) if key not in self.cache}
        if new:
            scores = self.window.score_masks(np.asarray(list(new.values())))
            if len(scores) != len(new) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores):
                raise ValueError("invalid fixed-target probability")
            self.cache.update(zip(new, map(float, scores)))
        return [self.cache[k] for k in keys]


def window_alignment(window, target, kind):
    if kind == "transformer":
        details = window.alignment()
        positions = details["document_word_indices"]
    else:
        positions = list(range(window.start, window.stop))
        details = {"window_start": window.start, "window_stop": window.stop,
                   "partial_word_indices": []}
    if window.target.label != target["target_label"] or target["word_idx"] not in positions:
        raise ValueError("target word/label mismatch with canonical decoder")
    if len(positions) != len(window.words) or positions != sorted(set(positions)):
        raise ValueError("invalid canonical window positions")
    return {"word_positions": positions, "target_local_idx": positions.index(target["word_idx"]),
            "alignment": details, "target_label_id": window.target.label_id}


def score_attempt(plan, target, method, seed, window, scorer, alignment, protocol):
    base = common_record(plan,target,method,seed)
    begin = time.monotonic()
    try:
        n = len(window.words)
        original, baseline = scorer([np.ones(n),np.zeros(n)])
        if method == "lime":
            diag = positional_lime_diagnostics(n, scorer, seed=seed,
                n_samples=protocol["explainers"]["lime"]["random_masks_per_fit"])
            values = diag.pop("attributions")
        elif method == "ig":
            values = window.explain(method, seed=seed, n_steps=protocol["explainers"]["ig"]["steps"])
            diag = ig_completeness(values, original, baseline)
            diag["ig_steps"] = protocol["explainers"]["ig"]["steps"]
        elif method == "attention" and plan["model_kind"] == "transformer":
            values = window.explain(method, seed=seed)
            diag = {"label_specific": False, "attention_policy": "last layer mean heads, sum by visible word"}
        else:
            raise ValueError("unsupported frozen method")
        values = np.asarray(values, dtype=float)
        if values.shape != (n,) or not np.isfinite(values).all():
            raise ValueError("one finite attribution per visible word required")
        primary = method != "lime" or seed == protocol["evaluation"]["primary_lime_seed"]
        controls = None
        if primary:
            controls = perturbation_controls(window.words, values, scorer,
                random_seeds=protocol["evaluation"]["controls"]["random_ranking_seeds"],
                k_values=protocol["evaluation"]["controls"]["top_k"], signed=method != "attention")
        # Bypass cache to catch unexpected model mutation or output drift.
        check = window.score_masks([np.ones(n),np.zeros(n)])
        if (window.target.label != target["target_label"] or not np.allclose(check, [original,baseline], atol=1e-6, rtol=1e-6)):
            raise ValueError("fixed target/model score changed during explanation")
        row = {**base, **alignment, "status":"scored", "signed": method != "attention",
               "attributions": values.tolist(), "diagnostics": diag, "controls": controls,
               "original_probability": original, "baseline_probability":baseline,
               "elapsed_seconds":time.monotonic()-begin}
        row = record_with_digest(row)
        validate_attempt(row,plan,target,method,seed)
        return row
    except Exception as exc:
        return failed_record(plan,target,method,seed,exc,elapsed=time.monotonic()-begin,
                             stage="explanation",alignment=alignment)


def failed_record(plan,target,method,seed,exc,*,elapsed=0.0,stage="target_setup",alignment=None):
    return record_with_digest({**common_record(plan,target,method,seed),
        **(alignment or {"word_positions":None,"target_local_idx":None}),
        "status":"failed", "stage":stage, "error":f"{type(exc).__name__}: {exc}",
        "signed":method!="attention", "attributions":None,"diagnostics":None,"controls":None,
        "elapsed_seconds":elapsed})


def collect_attempts(directory,plan):
    directory = Path(directory)
    expected = expected_records(plan)
    actual = {f.stem: f for f in (directory/"attempts").glob("*.json")}
    if set(actual) - set(expected):
        raise ValueError("unexpected attempt records in frozen phase")
    rows = []
    for key,(target,method,seed) in expected.items():
        if key in actual:
            row=load_json(actual[key]); validate_attempt(row,plan,target,method,seed); rows.append(row)
    target_frames={}
    for row in rows:
        if row["status"]!="scored":continue
        signature= {k:row[k] for k in ("word_positions","target_local_idx","alignment","target_label_id")}
        prior=target_frames.setdefault(row["target_id"],row)
        if (any(prior[k]!=v for k,v in signature.items()) or
            not close(prior["original_probability"],row["original_probability"]) or
            not close(prior["baseline_probability"],row["baseline_probability"])):
            raise ValueError("resumed attempts differ in exact fixed target/window/endpoint identity")
    return rows, len(expected)


def pair_rows(plan, rows, protocol):
    """Comparisons and seed stability are local diagnostics, not significance."""
    from itertools import combinations
    out=[]
    grouped={t["target_id"]:{} for t in plan["targets"]}
    for row in rows:
        grouped[row["target_id"]][(row["method"],row["seed"])]=row
    primary_seed=protocol["evaluation"]["primary_lime_seed"]
    for target, attempts in grouped.items():
        primary=[(m,r) for (m,s),r in attempts.items() if s==primary_seed]
        pairs=[]
        for (ma,a),(mb,b) in combinations(primary,2):
            row={"method_a":ma,"method_b":mb}
            if a["status"]==b["status"]=="scored":
                if a["word_positions"]!=b["word_positions"]:
                    raise ValueError("primary methods have different visible windows")
                row.update(status="scored", **attribution_agreement(a["attributions"], b["attributions"],
                           signed=a["signed"] and b["signed"], k_values=protocol["evaluation"]["controls"]["top_k"]))
            else: row.update(status="missing_or_failed")
            pairs.append(row)
        repeats={s:(r["attributions"] if r["status"]=="scored" else None)
                 for (m,s),r in attempts.items() if m=="lime"}
        out.append({"target_id":target,"pairwise":pairs,
                    "lime_stability":seed_stability(repeats,signed=True,
                        seeds=protocol["explainers"]["lime"]["seeds"],
                        k_values=protocol["evaluation"]["controls"]["top_k"])})
    return out


def phase_summary(directory, plan, protocol, *, finalize=False):
    rows, expected = collect_attempts(directory,plan)
    scored=sum(r["status"]=="scored" for r in rows)
    summary={"plan_id":identity(plan),"checkpoint_id":plan["checkpoint_id"],
             "split":plan["split"],"origin":plan["origin"],"expected_attempts":expected,
             "attempted":len(rows),"scored":scored,"failed":len(rows)-scored,
             "missing":expected-len(rows),"complete":bool(expected and scored==expected),
             "cumulative_attempt_seconds":sum(r["elapsed_seconds"] for r in rows)}
    if finalize and len(rows)==expected:
        attempts=jsonl(rows); pairs=jsonl(pair_rows(plan,rows,protocol))
        atomically_create(Path(directory)/"attempts.jsonl",attempts,require_same=True)
        atomically_create(Path(directory)/"pairwise.jsonl",pairs,require_same=True)
        summary.update(attempts_sha256=hashlib.sha256(attempts).hexdigest(),
                       pairwise_sha256=hashlib.sha256(pairs).hexdigest())
        immutable_json(Path(directory)/"completion.json",summary)
    return summary


def run_phase(directory,plan,window_for_target,protocol):
    directory=Path(directory); immutable_json(directory/"plan.json",plan)
    existing, _ =collect_attempts(directory,plan)
    done={r["attempt_id"] for r in existing}
    for target in plan["targets"]:
        pending=[(m,s) for m,s in plan["expected_methods"]
                 if attempt_key(target["target_id"],m,s) not in done]
        if not pending: continue
        start=time.monotonic()
        try:
            window=window_for_target(target)
            alignment=window_alignment(window,target,plan["model_kind"])
            scorer=CachedMaskScorer(window)
        except Exception as exc:
            for m,s in pending:
                row=failed_record(plan,target,m,s,exc,elapsed=(time.monotonic()-start)/len(pending))
                immutable_json(directory/"attempts"/f"{row['attempt_id']}.json",row)
            continue
        for m,s in pending:
            row=score_attempt(plan,target,m,s,window,scorer,alignment,protocol)
            validate_attempt(row,plan,target,m,s)
            immutable_json(directory/"attempts"/f"{row['attempt_id']}.json",row)
            print(f"{plan['model_kind']} seed {plan['model_seed']} {plan['split']} {target['target_id']} {m}/{s}: {row['status']}",flush=True)
    return phase_summary(directory,plan,protocol,finalize=True)


def canonical_predictor(registration,manifest,datasets,data_root,split):
    """Canonical original document inference plus target-bound context factory."""
    checkpoint=registration["checkpoint"]
    if manifest["model_kind"]=="transformer":
        from run_artifacts import load_transformer_bundle
        from explainers.document_window import DocumentWindowIndex
        model,tokenizer,loaded=load_transformer_bundle(checkpoint,"ncbi")
        if loaded!=manifest: raise ValueError("manifest changed after verification")
        index=DocumentWindowIndex(model,tokenizer,datasets[split],manifest,split=split)
        predictions=index.predictions(batch_size=manifest["hyperparameters"]["batch_size"])
        factory=lambda t:index.target(t["document_idx"],t["word_idx"],expected_label=t["target_label"])
    else:
        from data_loader import load_ncbi_disease
        from explainers.recurrent import (load_verified_recurrent,predict_document_tags,
             RecurrentScorer,RecurrentWindow)
        # Encoder training used named ncbi-{split} datasets; maintain exact
        # name equality and independently revalidate content against corpus.
        named=load_ncbi_disease(data_root,segment="document")
        for s,ds in named.items():
            if fingerprint(ds)["sha256"]!=fingerprint(datasets[s])["sha256"]:
                raise ValueError("recurrent corpus diverges from verified content")
        model,encoder,loaded=load_verified_recurrent(checkpoint,"ncbi",named,split=split)
        if loaded!=manifest: raise ValueError("manifest changed after verification")
        predictions=predict_document_tags(model,encoder,named[split],batch_size=manifest["hyperparameters"]["batch_size"])
        scorer=RecurrentScorer(model,encoder)
        factory=lambda t:RecurrentWindow(model,encoder,named[split].sentences[t["document_idx"]],
                  t["word_idx"],expected_label=t["target_label"],scorer=scorer)
    if split=="test" and predictions!=persisted_predictions(checkpoint,datasets[split]):
        raise ValueError("restored held-out predictions differ from canonical recognition benchmark")
    return predictions,factory


def persisted_predictions(checkpoint,dataset):
    stored=load_json(Path(checkpoint)/"predictions.json")
    if stored.get("y_true")!=dataset.tags:
        raise ValueError("stored recognition gold disagrees with official corpus")
    predictions=stored["y_pred"]
    if len(predictions)!=len(dataset.tags) or any(len(p)!=len(t) for p,t in zip(predictions,dataset.tags)):
        raise ValueError("stored recognition prediction coverage mismatch")
    return predictions


def cohort_gate(root,protocol,config,datasets):
    """All nine exact artifact registrations are required before formal dev."""
    root=Path(root); registrations={}
    for key in model_keys(protocol):
        reg=load_json(root/key/"registration.json")
        if reg.get("key")!=key or reg.get("config_id")!=identity(config):
            raise ValueError("registered cohort differs from frozen study config")
        _,actual=verify_checkpoint(reg["checkpoint"],reg["recreation_receipt"],datasets,protocol,config)
        if actual!=reg: raise ValueError("registered checkpoint or receipt changed")
        registrations[key]=reg
    if len({r["checkpoint_id"] for r in registrations.values()})!=len(registrations):
        raise ValueError("cohort reuses checkpoint identity across model/seed")
    return {"schema_version":1,"config_id":identity(config),"registrations":registrations}


def freeze_gate(root,protocol,config,datasets):
    """Require every dev record and all nine exact cohort registrations.

    At freeze time derive held-out target plans only from the already-persisted
    recognition tags. Test explanations are not executed here. Later runs
    independently reproduce those tags from the trained checkpoint first.
    """
    root=Path(root); gates={}; plans={}
    cohort=cohort_gate(root,protocol,config,datasets)
    if load_json(root/"frozen-dev-cohort.json")!=cohort:
        raise ValueError("development cohort not frozen or changed")
    registrations=cohort["registrations"]
    for key,reg in registrations.items():
        directory=root/key/"dev"
        plan=load_json(directory/"plan.json")
        if (plan.get("checkpoint_id")!=reg["checkpoint_id"] or plan.get("config_id")!=identity(config)
            or plan.get("model_kind")!=reg["model_kind"] or plan.get("model_seed")!=reg["model_seed"]
            or plan.get("split")!="dev" or plan.get("split_sha256")!=fingerprint(datasets["dev"])["sha256"]
            or plan.get("expected_methods")!=[list(m) for m in expected_methods(reg["model_kind"],protocol)]):
            raise ValueError("development plan not bound to exact registered model/protocol")
        dev_predictions=load_json(directory/"canonical-predictions.json")
        if (dev_predictions.get("checkpoint_id")!=reg["checkpoint_id"] or
                dev_predictions.get("split")!="dev" or
                build_plan(reg,"dev",datasets["dev"],dev_predictions["tags"],protocol)!=plan):
            raise ValueError("development selection differs from stored canonical decoder tags")
        summary=phase_summary(directory,plan,protocol,finalize=True)
        if not summary["complete"]:
            raise ValueError(f"development pilot incomplete or failed: {key}")
        gates[key]={"registration_id":identity(reg),"development_plan_id":identity(plan),
                    "completion_sha256":digest_file(directory/"completion.json"),
                    "development_predictions_sha256":digest_file(directory/"canonical-predictions.json"),
                    "explanation_runtime_sha256":digest_file(root/key/"explanation-runtime.json"),
                    "attempts_sha256":summary["attempts_sha256"],"pairwise_sha256":summary["pairwise_sha256"]}
    # No held-out target selection, even from already-persisted recognition
    # outputs, until ALL nine formal development phases have passed.
    for key,reg in registrations.items():
        plans[key]=build_plan(reg,"test",datasets["test"],
            persisted_predictions(reg["checkpoint"],datasets["test"]),protocol)
    return {"schema_version":1,"config_id":identity(config),"all_dev_passed":True,
            "development_cohort_id":identity(cohort),"cohort":gates,"test_plans":plans}


def ensure_root(root,config):
    root=Path(root).resolve()
    if (root == ROOT or ROOT in root.parents) and ROOT/"results" not in (root,*root.parents):
        raise ValueError("use a local output directory outside tracked repository paths")
    immutable_json(root/"study-config.json",config)
    return root


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["register","freeze-dev","run","freeze-test","status"],nargs="?",default="run")
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--archives",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--reproduction-receipt",type=Path)
    p.add_argument("--split",choices=["dev","test"],default="dev")
    args=p.parse_args(argv)
    try:
        protocol=load_protocol()
        datasets,corpus=verify_corpus(args.data_root,args.archives,protocol)
        config=engine_config(protocol,corpus)
        root=ensure_root(args.out_dir,config)
        if args.action=="status":
            status={}
            for key in model_keys(protocol):
                status[key]={}
                for split in ("dev","test"):
                    d=root/key/split
                    status[key][split]=(phase_summary(d,load_json(d/"plan.json"),protocol)
                        if (d/"plan.json").exists() else {"status":"not_run"})
            print(json.dumps(status,indent=2)); return 0
        if args.action=="freeze-dev":
            cohort=cohort_gate(root,protocol,config,datasets)
            immutable_json(root/"frozen-dev-cohort.json",cohort)
            print("All-nine-checkpoint cohort registered and frozen for formal development.")
            return 0
        if args.action=="freeze-test":
            frozen=freeze_gate(root,protocol,config,datasets)
            immutable_json(root/"frozen-test-plan.json",frozen)
            print("All-nine-model development gate verified; held-out plan frozen.")
            return 0
        if args.checkpoint is None: p.error("register/run requires --checkpoint")
        if args.action=="register":
            _,reg=verify_checkpoint(args.checkpoint,args.reproduction_receipt,datasets,protocol,config)
            if (root/"frozen-dev-cohort.json").exists():
                frozen=load_json(root/"frozen-dev-cohort.json")
                if frozen["registrations"].get(reg["key"])!=reg:
                    raise ValueError("cannot replace frozen checkpoint cohort")
            with exclusive_checkpoint_lock(root/reg["key"]):
                immutable_json(root/reg["key"]/"registration.json",reg)
            print(f"Registered verified {reg['key']}. Formal dev waits for freeze-dev.")
            return 0
        # Before any held-out model injection or target sampling, require and
        # independently regenerate the all-nine development/freeze gate.
        frozen=None
        if args.split=="test":
            frozen=load_json(root/"frozen-test-plan.json")
            if frozen!=freeze_gate(root,protocol,config,datasets):
                raise ValueError("held-out gate differs from immutable cohort/plan")
        cohort=load_json(root/"frozen-dev-cohort.json")
        if cohort!=cohort_gate(root,protocol,config,datasets):
            raise ValueError("formal development cohort differs from immutable registration")
        manifest,reg=verify_checkpoint(args.checkpoint,args.reproduction_receipt,datasets,protocol,config)
        if cohort["registrations"].get(reg["key"])!=reg:
            raise ValueError("checkpoint not in frozen formal study cohort")
        directory=root/reg["key"]
        with exclusive_checkpoint_lock(directory):
            if load_json(directory/"registration.json")!=reg:
                raise ValueError("checkpoint differs from frozen registered cohort")
            # Runtime versions are captured per model and must remain identical
            # across resumed phases. Platform differences require fresh output.
            runtime=explanation_runtime()
            immutable_json(directory/"explanation-runtime.json",runtime)
            predictions,factory=canonical_predictor(reg,manifest,datasets,args.data_root,args.split)
            plan=build_plan(reg,args.split,datasets[args.split],predictions,protocol)
            if frozen is not None and plan!=frozen["test_plans"][reg["key"]]:
                raise ValueError("held-out selected targets differ from frozen plan")
            immutable_json(directory/args.split/"canonical-predictions.json",
                {"checkpoint_id":reg["checkpoint_id"],"split":args.split,"tags":predictions})
            result=run_phase(directory/args.split,plan,factory,protocol)
            print(json.dumps(result,indent=2))
            return 0 if result["complete"] else 2
    except Exception as exc:
        # Setup errors cannot be silently interpreted as empty eligibility.
        # Use a unique local receipt so a corrected input can be retried.
        root=Path(args.out_dir).resolve()
        if (root != ROOT and ROOT not in root.parents) or ROOT/"results" in (root,*root.parents):
            atomic= {"status":"setup_failed","error":f"{type(exc).__name__}: {exc}",
                     "action":args.action,"split":args.split}
            immutable_json(root/"setup-failures"/f"{uuid4().hex}.json",atomic)
        print(f"Study setup failed: {exc}")
        return 2


if __name__=="__main__":
    raise SystemExit(main())
