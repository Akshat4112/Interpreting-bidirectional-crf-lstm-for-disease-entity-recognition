"""Explanation context for a word scored by the original document benchmark.

The training encoder is reused directly: no new tokenization, sliding-window
heuristic, truncation policy or inference-time context is introduced here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

from explainers.same_model import FixedTarget, TransformerSentence
from run_artifacts import fingerprint
from train_biobert import encode_split, predict_to_word_tags


class DocumentWindowIndex:
    """Index all scored word starts using the verified bundle's exact settings.

    ``dataset`` is the complete, normalized development or held-out split,
    never a resegmented subset. ``manifest`` must come from the trusted local
    bundle loader. The caller must enforce protocol freeze before opening any
    held-out split. The smoke CLI only accepts development data.
    """

    def __init__(self, model, tokenizer, dataset, manifest, *, split="dev"):
        if split not in {"dev", "test"}:
            raise ValueError("explanations require an explicit dev or test split")
        if manifest.get("model_kind") != "transformer":
            raise ValueError("expected a verified transformer bundle")
        evaluation = manifest["evaluation"]
        if (evaluation.get("segmentation") != "document" or
                evaluation.get("windowing") != "non-overlapping overflow windows"):
            raise ValueError("unsupported benchmark segmentation/windowing")
        if fingerprint(dataset)["sha256"] != manifest["splits"][split]["sha256"]:
            raise ValueError(f"{split} corpus differs from the verified bundle split")
        hp = manifest["hyperparameters"]
        if model.config.label2id != hp["label2id"]:
            raise ValueError("model label map differs from bundle label map")
        if not tokenizer.is_fast:
            raise ValueError("exact benchmark alignment requires a fast tokenizer")
        self.model, self.tokenizer = model.eval(), tokenizer
        self.dataset, self.split, self.manifest = dataset, split, manifest
        self.device = next(model.parameters()).device
        self.max_length = hp["max_length"]
        self.encoded = encode_split(dataset, tokenizer, hp["label2id"], self.max_length)
        self._locations = {}
        self._ordinals = []
        self._subtoken_counts = defaultdict(Counter)
        counts = defaultdict(int)
        for window_idx, doc_idx in enumerate(self.encoded.sample_mapping):
            self._ordinals.append(counts[doc_idx])
            counts[doc_idx] += 1
            self._subtoken_counts[doc_idx].update(
                w for w in self.encoded.word_ids[window_idx] if w is not None)
            for pos, (wid, offset) in enumerate(zip(self.encoded.word_ids[window_idx],
                                                     self.encoded.offsets[window_idx])):
                # This is the same selection used by predict_to_word_tags.
                if wid is None or offset[0] != 0:
                    continue
                key = (doc_idx, wid)
                if key in self._locations:
                    raise ValueError("duplicate scored word start")
                self._locations[key] = (window_idx, pos)
        expected = {(d, w) for d, words in enumerate(dataset.sentences)
                    for w in range(len(words))}
        if set(self._locations) != expected:
            raise ValueError("missing or unexpected scored word starts")

    def model_inputs(self, window_idx):
        """Copy the exact padded evaluator inputs (excluding loss labels)."""
        return {key: value.detach().clone().unsqueeze(0).to(self.device)
                for key, value in self.encoded[window_idx].items() if key != "labels"}

    def predictions(self, *, batch_size=16):
        """Reconstruct all original predictions via the benchmark decoder.

        Use the frozen model in evaluation mode with exact benchmark inputs.
        No gradients or gold-label loss are involved. A batched pass provides
        a parity check against each target's subsequent singleton forward.
        """
        import torch

        if batch_size < 1:
            raise ValueError("positive prediction batch_size required")
        parent = self

        class Evaluator:
            def predict(self, eval_dataset):
                if eval_dataset is not parent.encoded:
                    raise ValueError("unexpected evaluator dataset")
                arrays = []
                parent.model.eval()
                with torch.no_grad():
                    for start in range(0, len(eval_dataset), batch_size):
                        rows = [parent.model_inputs(i) for i in
                                range(start, min(start + batch_size, len(eval_dataset)))]
                        inputs = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
                        logits = parent.model(**inputs).logits
                        if not torch.isfinite(logits).all():
                            raise ValueError("nonfinite original prediction logits")
                        arrays.append(logits.detach().cpu().numpy())
                return SimpleNamespace(predictions=np.concatenate(arrays, axis=0))

        return predict_to_word_tags(Evaluator(), self.encoded, self.dataset,
                                    self.tokenizer, self.model.config.id2label)

    def target(self, document_idx, word_idx, expected_label=None):
        """Fix the benchmark's target word, window and original predicted tag."""
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
               for i in (document_idx, word_idx)):
            raise ValueError("document/word indices must be integers")
        if (document_idx, word_idx) not in self._locations:
            raise ValueError("target word outside reconstructed benchmark split")
        window_idx, target_pos = self._locations[(document_idx, word_idx)]
        return TransformerDocumentWindow(self, int(document_idx), int(word_idx),
                                         window_idx, target_pos, expected_label)


class TransformerDocumentWindow(TransformerSentence):
    """Reuse LIME/IG/attention and masking on a scored document window.

    ``words`` and each attribution vector are *window-visible word positions*,
    not a full-document vector. ``document_word_indices`` gives their original
    positions. A boundary word may have only some subtokens in this context;
    mask/aggregate exactly those visible subtokens. Out-of-window words are
    excluded, never interpreted as zero importance.
    """

    def __init__(self, index, document_idx, word_idx, window_idx, target_pos,
                 expected_label):
        import torch

        self.model, self.tokenizer, self.device = index.model, index.tokenizer, index.device
        self.document_idx, self.window_index = document_idx, window_idx
        self.window_ordinal = index._ordinals[window_idx]
        self.inputs = index.model_inputs(window_idx)
        self.ids = self.inputs["input_ids"]
        positions_by_word = defaultdict(list)
        for p, wid in enumerate(index.encoded.word_ids[window_idx]):
            if wid is not None:
                positions_by_word[wid].append(p)
        self.document_word_indices = sorted(positions_by_word)
        self.words = [index.dataset.sentences[document_idx][w]
                      for w in self.document_word_indices]
        self.positions = [positions_by_word[w] for w in self.document_word_indices]
        self.excluded_word_indices = sorted(set(range(len(index.dataset.sentences[document_idx])))
                                            - set(self.document_word_indices))
        self.partial_word_indices = []
        # Identify words split by an actual window boundary, including the
        # fragment containing its scored first subtoken and its continuation.
        for w in self.document_word_indices:
            count = index._subtoken_counts[document_idx][w]
            if count != len(positions_by_word[w]):
                self.partial_word_indices.append(w)
        self.target_pos = target_pos
        self.baseline_id = self.tokenizer.unk_token_id
        if self.baseline_id is None:
            raise ValueError("tokenizer has no UNK baseline token")
        self.baseline = self.ids.clone()
        for positions in self.positions:
            self.baseline[:, positions] = self.baseline_id
        with torch.no_grad():
            logits = self._logits(self.ids)[0, self.target_pos]
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite original target logits")
            label_id = int(logits.argmax().item())
        label = self.model.config.id2label[label_id]
        if expected_label is not None and label != expected_label:
            raise ValueError("original prediction differs from reconstructed benchmark tag")
        self.target = FixedTarget(word_idx, label_id, label)

    def alignment(self):
        """Report positional provenance without document text or model weights."""
        return {
            "document_idx": self.document_idx,
            "word_idx": self.target.word_idx,
            "target_label": self.target.label,
            "target_label_id": self.target.label_id,
            "window_index": self.window_index,
            "window_ordinal": self.window_ordinal,
            "target_subtoken_index": self.target_pos,
            "document_word_indices": self.document_word_indices.copy(),
            "excluded_word_indices": self.excluded_word_indices.copy(),
            "partial_word_indices": self.partial_word_indices.copy(),
        }
