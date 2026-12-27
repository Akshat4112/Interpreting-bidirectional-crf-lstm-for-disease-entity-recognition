"""
BioBERT / PubMedBERT fine-tuning for disease NER.

Token-classification fine-tuning via HuggingFace Transformers, with
seqeval entity-level metrics computed on the held-out test split. This
is the *modern* baseline missing from the original repo (Naive Bayes
vs. BiLSTM is not a 2026 baseline; PubMedBERT is).

Defaults to `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext`
(strong on biomedical text, abstract+fulltext variant). To use BioBERT
v1.1 instead pass `--model dmis-lab/biobert-v1.1`.

Saves predictions per token so the interpretability comparison module
can run attention-based attribution against the same checkpoints.

Requires: transformers, datasets, torch, seqeval. Will not run in
environments without GPU + HuggingFace Hub access.

Usage:
    python train_biobert.py \\
        --train ../data/ner-disease/train.iob \\
        --dev   ../data/ner-disease/dev.iob \\
        --test  ../data/ner-disease/test.iob \\
        --model microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \\
        --epochs 4 --batch-size 16 --seed 42
"""

from __future__ import annotations

import argparse
import os
from typing import Any
import time
from pathlib import Path

from data_loader import load_iob, NERDataset
from Evaluation import evaluate
from run_artifacts import new_run_dir, split_fingerprints, write_json, write_manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--segment", choices=["sentence", "document"], default="sentence")
    p.add_argument("--train", required=True)
    p.add_argument("--dev", required=True, help="Official development split")
    p.add_argument("--dataset", default="ncbi", help="Dataset identity for artifact validation")
    p.add_argument("--revision", default=None, help="Pin pretrained model revision for benchmarks")
    p.add_argument("--test", required=True)
    p.add_argument(
        "--model",
        default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    )
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=3e-5)
    p.add_argument("--max-length", type=int, default=192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="../models", help="Parent for unique run bundles")
    p.add_argument("--save-attention", action="store_true",
                   help="Cache last-layer attention on the test set for the "
                        "interpretability comparison.")
    return p.parse_args()


def encode_split(ds: NERDataset, tokenizer, label2id, max_length: int):
    """Encode all overflow windows, retaining word/sample offsets.

    Windows do not overlap. Only word-start subtokens receive supervision;
    continuation pieces are ignored. Full-word predictions are reconstructed
    using offsets, even when a word itself crosses a window boundary.
    """
    import torch
    from torch.utils.data import Dataset

    if len(ds.sentences) != len(ds.tags) or not ds.sentences:
        raise ValueError("Dataset must contain aligned nonempty sequences")
    if max_length <= tokenizer.num_special_tokens_to_add(pair=False):
        raise ValueError("max_length leaves no room for word tokens")
    for words, labels in zip(ds.sentences, ds.tags):
        if not words or len(words) != len(labels):
            raise ValueError("Sequences must be nonempty and token aligned")
        if set(labels) - label2id.keys():
            raise ValueError("Dataset contains unknown gold labels")

    enc = tokenizer(ds.sentences, is_split_into_words=True,
                    padding="max_length", truncation=True, max_length=max_length,
                    return_overflowing_tokens=True, return_offsets_mapping=True)
    mapping = enc["overflow_to_sample_mapping"]
    word_ids = [enc.word_ids(batch_index=i) for i in range(len(mapping))]
    offsets = enc["offset_mapping"]
    fields = [k for k in enc if k not in ("overflow_to_sample_mapping", "offset_mapping")]
    covered = [set() for _ in ds.sentences]
    items = []
    for window, sample in enumerate(mapping):
        aligned = []
        for wid, offset in zip(word_ids[window], offsets[window]):
            if wid is None or offset[0] != 0:
                aligned.append(-100)
            else:
                if wid in covered[sample]:
                    raise ValueError("Duplicate word-start token across windows")
                covered[sample].add(wid)
                aligned.append(label2id[ds.tags[sample][wid]])
        item = {key: torch.tensor(enc[key][window], dtype=torch.long) for key in fields}
        item["labels"] = torch.tensor(aligned, dtype=torch.long)
        # A window consisting solely of a very long word's continuation can
        # produce an all-ignore batch and NaN loss. Reject it explicitly.
        if all(label == -100 for label in aligned):
            raise ValueError("A word spans a complete context window; increase max_length")
        items.append(item)
    if any(ids != set(range(len(words))) for ids, words in zip(covered, ds.sentences)):
        raise ValueError("Tokenizer omitted one or more original words")

    class TaggedDataset(Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, idx):
            return items[idx]

    result = TaggedDataset()
    result.sample_mapping = list(mapping)
    result.word_ids = word_ids
    result.offsets = offsets
    return result


def predict_to_word_tags(trainer, eval_dataset, raw_ds, tokenizer, id2label):
    """Reconstruct one prediction for every original word from all windows."""
    import numpy as np

    out = trainer.predict(eval_dataset)
    logits = out.predictions[0] if isinstance(out.predictions, tuple) else out.predictions
    pred_ids = np.argmax(logits, axis=-1)
    if len(pred_ids) != len(eval_dataset):
        raise ValueError("Prediction/window count mismatch")
    tags = [[None] * len(words) for words in raw_ds.sentences]
    for window, sample in enumerate(eval_dataset.sample_mapping):
        for pos, (wid, offset) in enumerate(zip(eval_dataset.word_ids[window],
                                               eval_dataset.offsets[window])):
            if wid is not None and offset[0] == 0:
                if tags[sample][wid] is not None:
                    raise ValueError("Duplicate word prediction")
                tags[sample][wid] = id2label[int(pred_ids[window, pos])]
    if any(tag is None for sequence in tags for tag in sequence):
        raise ValueError("Missing predictions for original words")
    return tags


def make_training_arguments(args, *, has_dev):
    """Construct arguments against the pinned Transformers API."""
    from transformers import TrainingArguments
    return TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        eval_strategy="epoch" if has_dev else "no",
        save_strategy="epoch",
        logging_steps=50,
        seed=args.seed,
        report_to=[],
        load_best_model_at_end=has_dev,
        metric_for_best_model="eval_loss" if has_dev else None,
    )



def main() -> None:
    args = parse_args()

    import torch  # noqa: F401  (sanity import; clearer error if missing)
    from transformers import (
        AutoTokenizer,
        AutoModelForTokenClassification,
        TrainingArguments,
        Trainer,
        DataCollatorForTokenClassification,
        set_seed,
    )

    started = time.monotonic()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    set_seed(args.seed)

    train_ds = load_iob(args.train, name="train", segment=args.segment)
    dev_ds = load_iob(args.dev, name="dev", segment=args.segment)
    test_ds = load_iob(args.test, name="test", segment=args.segment)
    split_info = split_fingerprints(train=train_ds, dev=dev_ds, test=test_ds)

    labels = sorted({t for ts in train_ds.tags for t in ts})
    if "O" in labels:
        labels = ["O"] + [l for l in labels if l != "O"]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, revision=args.revision)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=id2label, label2id=label2id,
        revision=args.revision,
    )

    source_revision = getattr(model.config, "_commit_hash", None)
    run = new_run_dir(args.output_dir, "transformer", args.seed)
    args.output_dir = str(run / "trainer")
    train_enc = encode_split(train_ds, tokenizer, label2id, args.max_length)
    dev_enc = encode_split(dev_ds, tokenizer, label2id, args.max_length) if dev_ds else None

    targs = make_training_arguments(args, has_dev=dev_enc is not None)

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_enc,
        eval_dataset=dev_enc,
        tokenizer=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
    )
    trainer.train()

    checkpoint = run / "checkpoint"
    # Save the selected model and tokenizer together, excluding Trainer
    # optimizer pickle files from the inference artifact.
    trainer.model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    restored = AutoModelForTokenClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True)
    restored_tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, use_fast=True)
    # Verify the serialized checkpoint is the one actually evaluated.
    inference_args = TrainingArguments(output_dir=str(run / "inference"),
                                       per_device_eval_batch_size=args.batch_size,
                                       report_to=[], seed=args.seed)
    evaluator = Trainer(model=restored, args=inference_args, tokenizer=restored_tokenizer,
                        data_collator=DataCollatorForTokenClassification(restored_tokenizer))
    test_enc = encode_split(test_ds, restored_tokenizer, label2id, args.max_length)
    word_pred = predict_to_word_tags(evaluator, test_enc, test_ds, restored_tokenizer, id2label)
    metrics = evaluate(test_ds.tags, word_pred, print_report=True)
    metrics.update(model=args.model, seed=args.seed, run_dir=str(run),
                   manifest_path=str(run / "manifest.json"),
                   weights_path=str(checkpoint),
                   test_tokens=sum(map(len, test_ds.sentences)),
                   predicted_tokens=sum(map(len, word_pred)),
                   test_windows=len(test_enc), elapsed_seconds=time.monotonic() - started)
    write_json(run / "metrics.json", metrics)
    write_json(run / "predictions.json", {"y_pred": word_pred, "y_true": test_ds.tags})

    extra_artifacts = []
    if args.save_attention:
        _dump_attention(restored, restored_tokenizer, test_ds, str(run), args.max_length)
        extra_artifacts.append("test_attention.npy")
    best_checkpoint = trainer.state.best_model_checkpoint
    write_manifest(run, model_kind="transformer", dataset=args.dataset, splits=split_info,
                   seed=args.seed,
                   hyperparameters={"pretrained_model": args.model,
                                    "requested_revision": args.revision,
                                    "resolved_revision": source_revision,
                                    "epochs": args.epochs, "batch_size": args.batch_size,
                                    "learning_rate": args.learning_rate,
                                    "max_length": args.max_length, "label2id": label2id,
                                    "tokenizer_length": len(restored_tokenizer),
                                    "embedding_rows": restored.get_input_embeddings().num_embeddings},
                   evaluation={"metric": "strict IOB2 entity micro P/R/F1",
                               "selection": "minimum official dev loss",
                               "best_checkpoint": Path(best_checkpoint).name if best_checkpoint else None,
                               "best_dev_loss": trainer.state.best_metric,
                               "segmentation": args.segment, "windowing": "non-overlapping overflow windows"},
                   extra_artifacts=extra_artifacts)
    print(f"Run manifest: {run / 'manifest.json'}")


def _dump_attention(model, tokenizer, test_ds: NERDataset, out_dir: str, max_length: int) -> None:
    """Save mean last-layer attention per (sentence, predicted-token, source-token).

    Used by interpretability_compare.py to compare attention-based
    explanations against LIME and NB feature weights.
    """
    import numpy as np
    import torch

    model.eval()
    device = next(model.parameters()).device
    rows: list[dict[str, Any]] = []
    for sent_idx, words in enumerate(test_ds.sentences):
        enc = tokenizer(
            words, is_split_into_words=True, truncation=True,
            max_length=max_length, padding="max_length", return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        # last layer, mean over heads: (1, seq, seq)
        attn = out.attentions[-1].mean(dim=1).squeeze(0).cpu().numpy()
        rows.append({"sentence_idx": sent_idx, "attention_last_layer": attn.tolist()})
    np.save(os.path.join(out_dir, "test_attention.npy"), np.array(rows, dtype=object))


if __name__ == "__main__":
    main()
