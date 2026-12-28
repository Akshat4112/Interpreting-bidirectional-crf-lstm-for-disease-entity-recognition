"""Read-only validation of CRF marginals on a trusted saved checkpoint.

This verifies a deterministic development-only engineering smoke target. It
is not an explanation benchmark and does not perform held-out inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from data_loader import load_iob
from run_artifacts import digest_file, fingerprint, load_recurrent_bundle, validate_manifest

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_RESULTS = ROOT / "docs/benchmarks/ncbi-official-2026-12-27/results.json"


def verify_identity(bundle, dev_path, expected_manifest_sha256, origin):
    """Check explicit manifest digest, dataset identity and official hashes.

    Use a digest recorded in a trusted execution receipt: computing a digest
    from an untrusted manifest does not prove authenticity. For official
    originals, additionally verify the published benchmark's immutable
    manifest and per-artifact digests. A newly trained run is distinct even
    if its measured recognition scores happen to match the original.
    """
    if origin not in {"original-benchmark", "retrained-official", "synthetic"}:
        raise ValueError("Unknown checkpoint origin")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_manifest_sha256):
        raise ValueError("An exact expected manifest SHA-256 is required")
    bundle = Path(bundle)
    if (not bundle.is_dir() or bundle.is_symlink() or
            (bundle / "manifest.json").is_symlink()):
        raise ValueError("Use a regular verified run bundle directory")
    if digest_file(bundle / "manifest.json") != expected_manifest_sha256:
        raise ValueError("Manifest digest does not match expected execution receipt")
    dataset = "synthetic" if origin == "synthetic" else "ncbi"
    manifest = validate_manifest(bundle, expected_model_kind="bilstm_crf", expected_dataset=dataset)
    if (manifest["evaluation"].get("segmentation") != "document" or
            manifest["evaluation"].get("windowing") != "non-overlapping chunks"):
        raise ValueError("Expected document segmentation with non-overlapping chunks")
    if "dev" not in manifest["splits"]:
        raise ValueError("Checkpoint is missing development split fingerprint")
    dev = load_iob(dev_path, segment="document")
    actual_fp, expected_fp = fingerprint(dev), manifest["splits"]["dev"]
    for key in ("sha256", "sequences", "tokens"):
        if actual_fp[key] != expected_fp.get(key):
            raise ValueError(f"Development split mismatch: {key}")
    if dataset == "ncbi":
        results = json.loads(OFFICIAL_RESULTS.read_text(encoding="utf-8"))
        protocol = results["protocol"]
        official = protocol["corpus"]["splits"]
        if digest_file(dev_path) != official["dev"]["bio_sha256"]:
            raise ValueError("Development BIO bytes do not match frozen official corpus")
        for split, expected in results["official_normalized_split_sha256"].items():
            if manifest["splits"].get(split, {}).get("sha256") != expected:
                raise ValueError(f"Manifest split does not match frozen official corpus: {split}")
            recorded = manifest["splits"][split]
            if (recorded.get("sequences") != official[split]["unique_documents"] or
                    recorded.get("tokens") != official[split]["tokens"]):
                raise ValueError(f"Manifest split coverage mismatch: {split}")
        if manifest["seed"] not in protocol["seeds"]:
            raise ValueError("Unexpected official seed")
        for key, expected in protocol["recurrent"].items():
            if manifest["hyperparameters"].get(key) != expected:
                raise ValueError(f"Frozen recurrent hyperparameter mismatch: {key}")
        if manifest["evaluation"].get("selection") != "minimum official dev loss":
            raise ValueError("Expected official development-only checkpoint selection")
        receipts = results["models"]["bilstm_crf"]["runs"]
        originals = [r for r in receipts if r["manifest_sha256"] == expected_manifest_sha256]
        if origin == "original-benchmark":
            if (len(originals) != 1 or originals[0]["seed"] != manifest["seed"] or
                    originals[0]["artifact_sha256"] != manifest["artifacts"]):
                raise ValueError("Bundle does not match an original benchmark receipt")
        elif originals or any(r["artifact_sha256"]["model.keras"] == manifest["artifacts"]["model.keras"]
                              for r in receipts):
            raise ValueError("An original benchmark artifact must not be labeled retrained")
    return manifest, dev, actual_fp


def verify_checkpoint(bundle, dev_path, expected_manifest_sha256, origin):
    """Return sanitized development-only engineering checks, failing closed."""
    import numpy as np
    import tensorflow as tf

    bundle = Path(bundle)
    manifest, dev, dev_fp = verify_identity(bundle, dev_path, expected_manifest_sha256, origin)
    model, encoder, loaded = load_recurrent_bundle(bundle, expected_dataset=manifest["dataset"])
    if loaded != manifest or digest_file(bundle / "manifest.json") != expected_manifest_sha256:
        raise ValueError("Run manifest changed during verification")
    # Deterministic engineering smoke: first valid token in first document's
    # first chunk. This is not a research sampling strategy or a score claim.
    x_all, _ = encoder.transform(dev)
    ids = tf.constant(x_all[:1])
    mask = tf.not_equal(ids, encoder.word2idx["PAD"])
    length = int(tf.reduce_sum(tf.cast(mask, tf.int32)))
    crf = model.get_layer("crf")
    emission_model = tf.keras.Model(model.input, crf.input)
    decoded = model(ids, training=False)
    unary = tf.Variable(emission_model(ids, training=False))
    # The derivative of the independently implemented training-time log
    # partition function with respect to each emission is its exact marginal.
    with tf.GradientTape() as tape:
        log_partition = tf.reduce_sum(crf._log_norm(unary, tf.constant([length])))
    partition_gradient = tape.gradient(log_partition, unary)
    marginals = crf.token_marginals(unary, mask)
    np.testing.assert_allclose(marginals.numpy(), partition_gradient.numpy(), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(tf.reduce_sum(marginals[:, :length, :], -1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(marginals[:, length:, :], 0.0)
    np.testing.assert_array_equal(decoded.numpy(), model(ids, training=False).numpy())
    embedding, dropout, bilstm, dense, crf = model.layers[1:]
    embeddings = tf.Variable(embedding(ids))
    label = int(decoded[0, 0])
    with tf.GradientTape() as tape:
        latent = bilstm(dropout(embeddings, training=False), mask=mask, training=False)
        emissions = dense(latent, training=False)
        probability = crf.token_marginals(emissions, mask)[0, 0, label]
    gradient = tape.gradient(probability, embeddings)
    if gradient is None or not np.isfinite(gradient.numpy()).all():
        raise ValueError("Missing or nonfinite embedding gradient")
    if not np.isfinite(probability.numpy()):
        raise ValueError("Nonfinite fixed-target probability")
    np.testing.assert_allclose(probability, marginals[0, 0, label], atol=1e-6)
    return {
        "validation": "development-only engineering smoke (not explanation results)",
        "origin": origin, "model_kind": manifest["model_kind"], "seed": manifest["seed"],
        "manifest_sha256": expected_manifest_sha256,
        "checkpoint_sha256": manifest["artifacts"]["model.keras"],
        "code_provenance": manifest["code"], "dev_split_sha256": dev_fp["sha256"],
        "dev_coverage_check": {"documents": dev_fp["sequences"], "tokens": dev_fp["tokens"]},
        "smoke_target": {"document_index": 0, "chunk_index": 0, "token_index": 0, "chunk_length": length},
        "finite_target_probability": True, "finite_embedding_gradient": True,
        "max_partition_gradient_delta": float(tf.reduce_max(tf.abs(marginals - partition_gradient))),
        "viterbi_invariance": True, "heldout_inference_performed": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True,
                        help="Exact digest from trusted execution receipt")
    parser.add_argument("--origin", required=True,
                        choices=("original-benchmark", "retrained-official", "synthetic"))
    args = parser.parse_args(argv)
    result = verify_checkpoint(args.bundle, args.dev, args.expected_manifest_sha256, args.origin)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
