"""Versioned, self-contained local run bundles.

A manifest binds the exact checkpoint, encoder/tokenizer and evaluation
protocol. Hashes detect accidental pairing or modification, not signatures
or proof of trust. Use bundles from trusted sources only.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path
from uuid import uuid4

SCHEMA_VERSION = 1
MODEL_KINDS = {"bilstm", "bilstm_crf", "transformer"}


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    """Refuse to replace an existing artifact (including a run summary)."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def new_run_dir(root, model_kind, seed):
    if model_kind not in MODEL_KINDS:
        raise ValueError(f"Unknown model kind: {model_kind}")
    root = Path(root).resolve()
    root.mkdir(exist_ok=True, parents=True)
    run = root / f"{model_kind}-seed{int(seed)}-{uuid4().hex}"
    run.mkdir(exist_ok=False)
    return run


def fingerprint(ds):
    if not ds.sentences or len(ds.sentences) != len(ds.tags):
        raise ValueError("Empty or misaligned dataset")
    if any(not x or len(x) != len(y) for x, y in zip(ds.sentences, ds.tags)):
        raise ValueError("Empty or misaligned sequence")
    # Hash the normalized token/label sequences actually consumed; no data
    # itself is copied to the manifest. JSON avoids separator ambiguity.
    payload = json.dumps([ds.sentences, ds.tags], ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return {"name": ds.name, "sha256": hashlib.sha256(payload).hexdigest(),
            "sequences": len(ds.sentences), "tokens": sum(map(len, ds.sentences))}


def split_fingerprints(**splits):
    info = {name: fingerprint(ds) for name, ds in splits.items() if ds is not None}
    if len({v["sha256"] for v in info.values()}) != len(info):
        raise ValueError("Two dataset splits contain identical normalized data")
    return info


def software_versions():
    packages = (
        "numpy", "scikit-learn", "seqeval", "tensorflow-cpu", "tensorflow",
        "keras", "torch", "transformers", "tokenizers", "accelerate",
    )
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def code_provenance():
    root = Path(__file__).resolve().parents[1]
    try:
        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(root), *args], text=True,
                stderr=subprocess.DEVNULL).strip()
        return {"commit": git("rev-parse", "HEAD"),
                "working_tree_dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "working_tree_dirty": None}


def _regular_artifact(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("Artifact path must be relative to run directory")
    file = root / relative
    if file.is_symlink() or any(p.is_symlink() for p in file.parents if p != root.parent):
        raise ValueError("Symbolic links are not valid bundle artifacts")
    if not file.is_file() or root not in file.resolve().parents:
        raise ValueError(f"Missing or invalid artifact: {relative}")
    return file


def _checkpoint_files(root, model_kind):
    if model_kind == "transformer":
        files = [str(p.relative_to(root)) for p in (root / "checkpoint").rglob("*")
                 if p.is_file()]
        required = {"checkpoint/config.json", "checkpoint/tokenizer_config.json",
                    "checkpoint/tokenizer.json"}
        if not required.issubset(files) or not any(p.endswith(".safetensors") for p in files):
            raise ValueError("Incomplete checkpoint/tokenizer or missing safetensors")
        if any(p.endswith((".bin", ".pt", ".pkl", ".pickle")) for p in files):
            raise ValueError("Unsafe serialized files are not allowed in inference checkpoint")
        return set(files)
    return {"model.keras", "encoder.json"}


def write_manifest(root, *, model_kind, dataset, splits, seed, hyperparameters,
                   evaluation, extra_artifacts=()):
    root = Path(root).resolve()
    paths = _checkpoint_files(root, model_kind) | {
        "metrics.json", "predictions.json"} | set(extra_artifacts)
    manifest = {
        "schema_version": SCHEMA_VERSION, "run_id": root.name,
        "model_kind": model_kind, "dataset": dataset, "splits": splits,
        "seed": seed, "hyperparameters": hyperparameters,
        "evaluation": evaluation, "software": software_versions(),
        "code": code_provenance(),
        "artifacts": {p: digest_file(_regular_artifact(root, p)) for p in sorted(paths)},
    }
    write_json(root / "manifest.json", manifest)
    return validate_manifest(root)


def validate_manifest(run_dir, expected_model_kind=None, expected_dataset=None):
    """Validate metadata and all bound files before attempting model loading."""
    supplied = Path(run_dir)
    if not supplied.is_dir() or supplied.is_symlink():
        raise ValueError("Use the exact run directory, not a glob or weight filename")
    root = supplied.resolve()
    manifest = json.loads(_regular_artifact(root, "manifest.json").read_text())
    required = {"schema_version", "run_id", "model_kind", "dataset", "splits",
                "seed", "hyperparameters", "evaluation", "software", "code", "artifacts"}
    if not required.issubset(manifest) or manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported or incomplete manifest")
    kind = manifest["model_kind"]
    if kind not in MODEL_KINDS or manifest["run_id"] != root.name:
        raise ValueError("Invalid bundle identity")
    if expected_model_kind is not None and kind != expected_model_kind:
        raise ValueError("Model kind does not match expected model")
    if expected_dataset is not None and manifest["dataset"] != expected_dataset:
        raise ValueError("Dataset does not match expected dataset")
    required_files = _checkpoint_files(root, kind) | {"metrics.json", "predictions.json"}
    if not required_files.issubset(manifest["artifacts"]):
        raise ValueError("Incomplete artifact hashes")
    for path, digest in manifest["artifacts"].items():
        if digest_file(_regular_artifact(root, path)) != digest:
            raise ValueError(f"Artifact hash mismatch: {path}")
    if not {"train", "test"}.issubset(manifest["splits"]):
        raise ValueError("Missing split fingerprints")
    return manifest


def load_recurrent_bundle(run_dir, expected_dataset=None):
    manifest = validate_manifest(run_dir, expected_dataset=expected_dataset)
    if manifest["model_kind"] not in {"bilstm", "bilstm_crf"}:
        raise ValueError("Not a recurrent model bundle")
    from Train import Encoder, _require_tf
    from crf_layer import CRF
    import tensorflow as tf
    encoder = Encoder.load(Path(run_dir) / "encoder.json")
    hp = manifest["hyperparameters"]
    if encoder.max_len != hp["max_len"] or encoder.vocab_size != hp["vocab_size"]:
        raise ValueError("Encoder hyperparameters do not match manifest")
    _require_tf()
    model = tf.keras.models.load_model(Path(run_dir) / "model.keras", compile=False)
    if model.input_shape[-1] != encoder.max_len:
        raise ValueError("Model input length does not match encoder")
    embedding = next((layer for layer in model.layers
                      if isinstance(layer, tf.keras.layers.Embedding)), None)
    if embedding is None or embedding.input_dim != max(encoder.word2idx.values()) + 1:
        raise ValueError("Model vocabulary size does not match encoder")
    last = model.layers[-1]
    if manifest["model_kind"] == "bilstm_crf":
        if not isinstance(last, CRF) or last.n_tags != len(encoder.tag2idx):
            raise ValueError("CRF tag count does not match encoder")
    elif isinstance(last, CRF) or model.output_shape[-1] != len(encoder.tag2idx):
        raise ValueError("Softmax tag count does not match encoder")
    if manifest["hyperparameters"]["tag2idx"] != encoder.tag2idx:
        raise ValueError("Model labels do not match encoder")
    return model, encoder, manifest


def load_transformer_bundle(run_dir, expected_dataset=None):
    manifest = validate_manifest(run_dir, "transformer", expected_dataset)
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    checkpoint = Path(run_dir) / "checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True)
    hp = manifest["hyperparameters"]
    if model.config.label2id != hp["label2id"] or model.config.num_labels != len(hp["label2id"]):
        raise ValueError("Model label map does not match manifest")
    embedding_rows = model.get_input_embeddings().num_embeddings
    if (len(tokenizer) != hp["tokenizer_length"] or embedding_rows != hp["embedding_rows"]
            or max(tokenizer.get_vocab().values()) >= embedding_rows):
        raise ValueError("Model vocabulary does not match tokenizer")
    return model, tokenizer, manifest
