"""
BiLSTM and BiLSTM-CRF training for disease NER.

Two changes vs. the original Train.py:

1. There is now a real BiLSTM-CRF variant. The CRF layer is implemented
   in `crf_layer.py` (no `keras-contrib` / `tensorflow-addons`
   dependency, both of which are unmaintained as of 2025).

2. Evaluation runs on the held-out NCBI test set (test.iob), not on a
   train-internal validation split, and uses entity-level seqeval
   metrics. The previous setup never touched test.iob.

Seed control is exposed via `seed=` so the multi-seed runner can
aggregate mean ± std.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from collections import Counter
from typing import Any

import numpy as np

from data_loader import NERDataset
from Evaluation import evaluate
from run_artifacts import new_run_dir, split_fingerprints, write_json, write_manifest

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.utils import pad_sequences
    _TF_OK = True
except Exception as _e:  # pragma: no cover
    _TF_OK = False
    _TF_IMPORT_ERR = _e


def _require_tf() -> None:
    if not _TF_OK:
        raise ImportError(
            f"TensorFlow is not available in this environment ({_TF_IMPORT_ERR}). "
            "Install requirements/tensorflow.txt using Python 3.11 to train recurrent models."
        )


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if _TF_OK:
        tf.random.set_seed(seed)


class Encoder:
    """Builds and applies (word2idx, tag2idx) over an `NERDataset`."""

    def __init__(self, max_len: int = 114, vocab_size: int = 5000):
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.word2idx: dict[str, int] = {}
        self.tag2idx: dict[str, int] = {}

    def fit(self, train: NERDataset) -> "Encoder":
        word_cnt: Counter[str] = Counter()
        for s in train.sentences:
            word_cnt.update(s)
        most_common = [w for w, _ in word_cnt.most_common() if w not in {"PAD", "UNK"}][:self.vocab_size]
        self.word2idx = {"PAD": 0, "UNK": 1}
        for i, w in enumerate(most_common, start=2):
            self.word2idx[w] = i
        labels = train.label_set()
        self.tag2idx = {t: i for i, t in enumerate(labels)}
        return self

    @property
    def idx2tag(self) -> dict[int, str]:
        return {i: t for t, i in self.tag2idx.items()}

    def transform(self, ds: NERDataset) -> tuple[np.ndarray, np.ndarray]:
        _require_tf()
        unk = self.word2idx["UNK"]
        pad_w = self.word2idx["PAD"]
        pad_y = self.tag2idx.get("O", 0)
        if self.max_len < 1:
            raise ValueError("max_len must be positive")
        if len(ds.sentences) != len(ds.tags):
            raise ValueError("Sentence/tag sequence count mismatch")
        X, y = [], []
        for words, tags in zip(ds.sentences, ds.tags):
            if not words or len(words) != len(tags):
                raise ValueError("Sequences must be nonempty and token aligned")
            unknown = set(tags) - self.tag2idx.keys()
            if unknown:
                raise ValueError(f"Unknown gold labels: {sorted(unknown)}")
            for start in range(0, len(words), self.max_len):
                X.append([unk if w == "PAD" else self.word2idx.get(w, unk)
                          for w in words[start:start+self.max_len]])
                y.append([self.tag2idx[t] for t in tags[start:start+self.max_len]])
        if not X:
            raise ValueError("Dataset must contain at least one sequence")
        X = pad_sequences(maxlen=self.max_len, sequences=X, padding="post",
                          truncating="post", value=pad_w)
        y = pad_sequences(maxlen=self.max_len, sequences=y, padding="post",
                          truncating="post", value=pad_y)
        return X, y

    def decode_predictions(self, ds: NERDataset, pred_ids: np.ndarray) -> list[list[str]]:
        """Reassemble nonoverlapping chunks into complete original sequences."""
        idx2tag = self.idx2tag
        out, cursor = [], 0
        for sent in ds.sentences:
            tags = []
            for start in range(0, len(sent), self.max_len):
                if cursor >= len(pred_ids):
                    raise ValueError("Missing chunk predictions")
                n = min(len(sent) - start, self.max_len)
                row = pred_ids[cursor]
                if len(row) < n:
                    raise ValueError("Chunk prediction is shorter than its input")
                for value in row[:n]:
                    if int(value) not in idx2tag:
                        raise ValueError(f"Unknown predicted label id: {value}")
                    tags.append(idx2tag[int(value)])
                cursor += 1
            out.append(tags)
        if cursor != len(pred_ids):
            raise ValueError("Unexpected extra chunk predictions")
        return out

    def save(self, path) -> None:
        """Save the complete encoder as non-executable JSON beside its model."""
        write_json(path, {"max_len": self.max_len, "vocab_size": self.vocab_size,
                          "word2idx": self.word2idx, "tag2idx": self.tag2idx})

    @classmethod
    def load(cls, path) -> "Encoder":
        payload = json.loads(Path(path).read_text())
        enc = cls(max_len=payload["max_len"], vocab_size=payload["vocab_size"])
        enc.word2idx, enc.tag2idx = payload["word2idx"], payload["tag2idx"]
        if (type(enc.max_len) is not int or enc.max_len < 1 or
                type(enc.vocab_size) is not int or enc.vocab_size < 1):
            raise ValueError("Invalid encoder dimensions")
        for mapping in (enc.word2idx, enc.tag2idx):
            if (not mapping or any(type(v) is not int for v in mapping.values()) or
                    sorted(mapping.values()) != list(range(len(mapping)))):
                raise ValueError("Invalid encoder index mapping")
        if enc.word2idx.get("PAD") != 0 or enc.word2idx.get("UNK") != 1 or enc.tag2idx.get("O") != 0:
            raise ValueError("Invalid encoder reserved indices")
        if len(enc.word2idx) > enc.vocab_size + 2:
            raise ValueError("Encoder exceeds vocabulary limit")
        return enc


def build_bilstm(n_words: int, n_tags: int, max_len: int) -> "keras.Model":
    _require_tf()
    inp = keras.Input(shape=(max_len,))
    x = layers.Embedding(input_dim=n_words, output_dim=50, input_length=max_len, mask_zero=True)(inp)
    x = layers.SpatialDropout1D(0.1)(x)
    x = layers.Bidirectional(layers.LSTM(units=100, return_sequences=True, recurrent_dropout=0.1))(x)
    out = layers.TimeDistributed(layers.Dense(n_tags, activation="softmax"))(x)
    model = keras.Model(inp, out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_bilstm_crf(n_words: int, n_tags: int, max_len: int) -> "keras.Model":
    _require_tf()
    from crf_layer import CRF  # local, lazy

    inp = keras.Input(shape=(max_len,))
    x = layers.Embedding(input_dim=n_words, output_dim=50, input_length=max_len, mask_zero=True)(inp)
    x = layers.SpatialDropout1D(0.1)(x)
    x = layers.Bidirectional(layers.LSTM(units=100, return_sequences=True, recurrent_dropout=0.1))(x)
    x = layers.TimeDistributed(layers.Dense(n_tags))(x)
    crf = CRF(n_tags, name="crf")
    out = crf(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss=crf.loss, metrics=[crf.accuracy])
    return model


def train_and_eval(
    train_ds: NERDataset,
    test_ds: NERDataset,
    *,
    dev_ds: NERDataset,
    dataset: str,
    segment: str = "sentence",
    model_kind: str = "bilstm",
    epochs: int = 20,
    batch_size: int = 32,
    seed: int = 42,
    max_len: int = 114,
    vocab_size: int = 5000,
    save_dir: str = "../models",
    return_predictions: bool = False,
) -> dict[str, Any]:
    """Select checkpoint by official-development loss, evaluate held-out test once."""
    _require_tf()
    started = time.monotonic()
    if epochs < 1 or batch_size < 1 or vocab_size < 1:
        raise ValueError("epochs, batch_size and vocab_size must be positive")
    if dev_ds is None:
        raise ValueError("A separate development split is required")
    split_info = split_fingerprints(train=train_ds, dev=dev_ds, test=test_ds)
    keras.backend.clear_session()
    set_global_seed(seed)

    enc = Encoder(max_len=max_len, vocab_size=vocab_size).fit(train_ds)
    X_tr, y_tr = enc.transform(train_ds)
    X_dev, y_dev = enc.transform(dev_ds)
    n_words = max(enc.word2idx.values()) + 1
    n_tags = len(enc.tag2idx)

    if model_kind == "bilstm":
        model = build_bilstm(n_words, n_tags, enc.max_len)
        y_tr_fit = y_tr.reshape(*y_tr.shape, 1)
        y_dev_fit = y_dev.reshape(*y_dev.shape, 1)
    elif model_kind == "bilstm_crf":
        model = build_bilstm_crf(n_words, n_tags, enc.max_len)
        y_tr_fit, y_dev_fit = y_tr, y_dev
    else:
        raise ValueError(f"unknown model_kind: {model_kind}")

    run = new_run_dir(save_dir, model_kind, seed)
    checkpoint = run / "model.keras"
    enc.save(run / "encoder.json")
    history = model.fit(
        X_tr, y_tr_fit, batch_size=batch_size, epochs=epochs,
        validation_data=(X_dev, y_dev_fit), verbose=2,
        callbacks=[keras.callbacks.ModelCheckpoint(
            str(checkpoint), monitor="val_loss", mode="min", save_best_only=True)],
    )
    val_losses = history.history["val_loss"]
    if not val_losses or not all(np.isfinite(val_losses)):
        raise ValueError("Invalid development loss; refusing to publish a successful manifest")
    selected_epoch = int(np.argmin(val_losses)) + 1
    # Inference using the saved checkpoint itself proves that the stored
    # model is loadable. No legacy .h5 or weights-only fallback.
    model = keras.models.load_model(checkpoint, compile=False)

    X_te, _ = enc.transform(test_ds)
    raw = model.predict(X_te, batch_size=batch_size, verbose=0)
    pred_ids = raw.argmax(-1) if model_kind == "bilstm" else raw
    y_pred_seqs = enc.decode_predictions(test_ds, pred_ids)
    y_true_seqs = test_ds.tags

    metrics = evaluate(y_true_seqs, y_pred_seqs, print_report=True)
    metrics.update(model_kind=model_kind, seed=seed, weights_path=str(checkpoint),
                   run_dir=str(run), manifest_path=str(run / "manifest.json"),
                   selected_epoch=selected_epoch,
                   test_tokens=sum(map(len, test_ds.sentences)),
                   predicted_tokens=sum(map(len, y_pred_seqs)),
                   elapsed_seconds=time.monotonic() - started)
    write_json(run / "metrics.json", metrics)
    write_json(run / "predictions.json", {"y_pred": y_pred_seqs, "y_true": y_true_seqs})
    write_manifest(run, model_kind=model_kind, dataset=dataset, splits=split_info,
                   seed=seed,
                   hyperparameters={"epochs": epochs, "batch_size": batch_size,
                                    "max_len": enc.max_len, "vocab_size": enc.vocab_size,
                                    "tag2idx": enc.tag2idx, "learning_rate": 1e-3},
                   evaluation={"metric": "strict IOB2 entity micro P/R/F1",
                               "selection": "minimum official dev loss",
                               "selected_epoch": selected_epoch,
                               "dev_loss": [float(x) for x in val_losses],
                               "segmentation": segment, "windowing": "non-overlapping chunks"})
    if return_predictions:
        metrics["y_pred"], metrics["y_true"] = y_pred_seqs, y_true_seqs
    return metrics
