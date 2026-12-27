"""Same-checkpoint, fixed-target explanations with position-preserving masks."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from explainers.local_surrogate import positional_lime


@dataclass
class FixedTarget:
    word_idx: int
    label_id: int
    label: str


class TransformerSentence:
    """Freeze tokenization and target label once for a sentence.

    Every original subtoken of a removed word is replaced by the model's
    baseline token ID; special tokens, positions, types and attention mask
    remain fixed. Reject incomplete token coverage rather than padding zeros.
    """
    def __init__(self, model, tokenizer, words, target_word_idx, *, max_length=192):
        import torch
        if not words or not 0 <= target_word_idx < len(words):
            raise ValueError("target word is outside sentence")
        self.model, self.tokenizer = model.eval(), tokenizer
        self.words = list(words)
        self.device = next(model.parameters()).device
        enc = tokenizer(list(words), is_split_into_words=True, truncation=False,
                        return_tensors="pt")
        self.inputs = {k: v.to(self.device) for k, v in enc.items()}
        self.ids = self.inputs["input_ids"]
        if self.ids.shape[1] > max_length:
            raise ValueError("sentence exceeds configured explanation window")
        word_ids = enc.word_ids()
        self.positions = [[i for i, wid in enumerate(word_ids) if wid == w]
                          for w in range(len(words))]
        if any(not p for p in self.positions):
            raise ValueError("tokenization lost one or more original words")
        self.target_pos = self.positions[target_word_idx][0]
        self.baseline_id = tokenizer.unk_token_id
        if self.baseline_id is None:
            raise ValueError("tokenizer has no UNK baseline token")
        self.baseline = self.ids.clone()
        for positions in self.positions:
            self.baseline[:, positions] = self.baseline_id
        with torch.no_grad():
            logits = self._logits(self.ids)
            label_id = int(logits[0, self.target_pos].argmax().item())
        self.target = FixedTarget(target_word_idx, label_id,
                                  str(model.config.id2label.get(label_id, label_id)))

    def _model_args(self, ids):
        return {k: (ids if k == "input_ids" else v.expand(ids.shape[0], -1))
                for k, v in self.inputs.items()}

    def _logits(self, ids):
        return self.model(**self._model_args(ids)).logits

    def _probabilities(self, ids):
        return self._logits(ids)[:, self.target_pos, :].softmax(-1)[:, self.target.label_id]

    def score_masks(self, masks):
        import torch
        masks = np.asarray(masks, dtype=bool)
        if masks.ndim != 2 or masks.shape[1] != len(self.words):
            raise ValueError("mask shape does not match word positions")
        scores = []
        # Keep inference bounded even when the LIME neighborhood is large.
        with torch.no_grad():
            for chunk in np.array_split(masks, max(1, (len(masks) + 15)//16)):
                ids = self.ids.repeat(len(chunk), 1)
                for w, positions in enumerate(self.positions):
                    removed = torch.as_tensor(~chunk[:, w], device=self.device)
                    for pos in positions:
                        ids[removed, pos] = self.baseline_id
                scores.extend(self._probabilities(ids).detach().cpu().tolist())
        return scores

    def explain(self, method, *, seed=42, n_samples=256, n_steps=25):
        if method == "lime":
            return positional_lime(len(self.words), self.score_masks, seed=seed,
                                   n_samples=n_samples)
        if method == "attention":
            import torch
            with torch.no_grad():
                out = self.model(**self._model_args(self.ids), output_attentions=True)
            if not out.attentions or out.attentions[-1] is None:
                raise ValueError("checkpoint does not expose last-layer attention")
            attn = out.attentions[-1].mean(dim=1)[0, self.target_pos].detach().cpu()
            return [float(attn[p].sum().item()) for p in self.positions]
        if method == "ig":
            from captum.attr import LayerIntegratedGradients
            lig = LayerIntegratedGradients(self._probabilities,
                                           self.model.get_input_embeddings())
            attributions = lig.attribute(inputs=self.ids, baselines=self.baseline,
                                         n_steps=n_steps, internal_batch_size=16)
            signed = attributions.detach().sum(-1)[0].cpu()
            return [float(signed[p].sum().item()) for p in self.positions]
        raise ValueError(f"unknown method: {method}")
