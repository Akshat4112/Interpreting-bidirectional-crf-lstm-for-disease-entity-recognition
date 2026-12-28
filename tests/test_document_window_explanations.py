from pathlib import Path
import json
from types import SimpleNamespace
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
try:
    import torch
    import transformers
    import captum
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional transformer stack unavailable")
class DocumentWindowTests(unittest.TestCase):
    def setUp(self):
        from data_loader import NERDataset
        from explainers.document_window import DocumentWindowIndex
        from run_artifacts import fingerprint
        from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        vocab = root / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nalpha\nbeta\n##s\n")
        self.tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
        self.labels = {"O": 0, "B-DISEASE": 1, "I-DISEASE": 2}
        self.model = BertForTokenClassification(BertConfig(
            vocab_size=8, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
            num_attention_heads=2, num_labels=3, label2id=self.labels,
            id2label={v: k for k, v in self.labels.items()}, max_position_embeddings=32,
            attn_implementation="eager"))
        # Three word pieces per window. Word 2 has its scored beginning in
        # window zero and its continuation (##s) in window one. Repeated
        # surface forms must remain separate positions.
        self.dev = NERDataset([["alpha", "beta", "betas", "alpha", "beta"],
                               ["alpha", "alpha"], ["betas", "alpha"]],
                              [["O", "O", "B-DISEASE", "I-DISEASE", "O"],
                               ["B-DISEASE", "O"], ["O", "O"]], "fixture-dev")
        self.manifest = {"model_kind": "transformer", "dataset": "ncbi",
                         "evaluation": {"segmentation": "document",
                                        "windowing": "non-overlapping overflow windows"},
                         "hyperparameters": {"max_length": 5, "label2id": self.labels},
                         "splits": {"dev": fingerprint(self.dev)}}
        self.index = DocumentWindowIndex(self.model, self.tokenizer, self.dev, self.manifest)

    def test_exact_scoring_window_coverage_and_partial_words(self):
        from train_biobert import encode_split, predict_to_word_tags
        encoded = encode_split(self.dev, self.tokenizer, self.labels, 5)
        batch = {key: torch.stack([encoded[i][key] for i in range(len(encoded))])
                 for key in encoded[0] if key != "labels"}
        with torch.no_grad():
            logits = self.model(**batch).logits.detach().cpu().numpy()
        trainer = SimpleNamespace(predict=lambda ds: SimpleNamespace(predictions=logits))
        expected = predict_to_word_tags(trainer, encoded, self.dev, self.tokenizer,
                                        self.model.config.id2label)
        self.assertEqual(self.index.predictions(batch_size=2), expected)
        self.assertEqual(len(encoded), 4)
        for doc, words in enumerate(self.dev.sentences):
            for w in range(len(words)):
                c = self.index.target(doc, w, expected_label=expected[doc][w])
                self.assertEqual(c.target.word_idx, w)
                self.assertEqual(encoded.word_ids[c.window_index][c.target_pos], w)
                self.assertEqual(encoded.offsets[c.window_index][c.target_pos][0], 0)
                for key, input_tensor in c.inputs.items():
                    torch.testing.assert_close(input_tensor[0], encoded[c.window_index][key])
        head = self.index.target(0, 2)
        self.assertEqual(head.window_ordinal, 0)
        self.assertEqual(head.document_word_indices, [0, 1, 2])
        self.assertEqual(head.partial_word_indices, [2])
        self.assertEqual(head.excluded_word_indices, [3, 4])
        tail = self.index.target(0, 3)
        self.assertEqual(tail.window_ordinal, 1)
        self.assertEqual(tail.document_word_indices, [2, 3, 4])
        self.assertEqual(tail.partial_word_indices, [2])
        self.assertEqual(tail.excluded_word_indices, [0, 1])
        self.assertEqual(tail.target_pos, 2)
        self.assertNotEqual(tail.positions[0], tail.positions[1])
        duplicate_words = self.index.target(1, 0)
        self.assertEqual(duplicate_words.words, ["alpha", "alpha"])
        self.assertNotEqual(duplicate_words.positions[0], duplicate_words.positions[1])
        multisubtoken = self.index.target(2, 0)
        self.assertEqual(multisubtoken.positions[0], [1, 2])
        self.assertEqual(multisubtoken.partial_word_indices, [])

    def test_masking_and_all_three_explainers_preserve_target(self):
        c = self.index.target(0, 3)
        old_ids = c.ids.clone()
        old_inputs = {k: v.clone() for k, v in c.inputs.items()}
        old_label = c.target.label_id
        masks = np.array([[True, True, True], [False, True, True], [False, False, False]])
        actual = c.score_masks(masks)
        for row, score in zip(masks, actual):
            ids = old_ids.clone()
            for keep, positions in zip(row, c.positions):
                if not keep:
                    ids[:, positions] = c.baseline_id
            with torch.no_grad():
                probs = self.model(**{**old_inputs, "input_ids": ids}).logits.softmax(-1)
            self.assertAlmostEqual(score, probs[0, c.target_pos, old_label].item(), places=6)
        for method in ("lime", "ig", "attention"):
            vals = c.explain(method, n_samples=16, n_steps=4)
            self.assertEqual(len(vals), len(c.document_word_indices))
            self.assertTrue(np.isfinite(vals).all())
            self.assertEqual(c.target.label_id, old_label)
        with torch.no_grad():
            scores = self.model(**old_inputs, output_attentions=True).attentions[-1].mean(dim=1)
        expected = [float(scores[0, c.target_pos, p].sum()) for p in c.positions]
        np.testing.assert_allclose(c.explain("attention"), expected, atol=1e-7)
        self.assertGreaterEqual(min(expected), 0)
        torch.testing.assert_close(c.ids, old_ids)
        for key in old_inputs:
            torch.testing.assert_close(c.inputs[key], old_inputs[key])
        # Padded edge window: neither padding nor special-token IDs change.
        from captum.attr import LayerIntegratedGradients
        multisubtoken = self.index.target(2, 0)
        raw = LayerIntegratedGradients(multisubtoken._probabilities, self.model.get_input_embeddings()).attribute(
            inputs=multisubtoken.ids, baselines=multisubtoken.baseline, n_steps=4, internal_batch_size=16)
        signed = raw.detach().sum(-1)[0].cpu()
        np.testing.assert_allclose(multisubtoken.explain("ig", n_steps=4),
                                   [float(signed[p].sum()) for p in multisubtoken.positions], atol=1e-7)
        edge = self.index.target(1, 1)
        position_set = {p for positions in edge.positions for p in positions}
        for p in range(edge.ids.shape[1]):
            if p not in position_set:
                self.assertEqual(edge.baseline[0, p].item(), edge.ids[0, p].item())

    def test_rejects_mismatched_target_split_window_and_omitted_tokens(self):
        from explainers.document_window import DocumentWindowIndex
        from data_loader import NERDataset
        from run_artifacts import fingerprint
        with self.assertRaisesRegex(ValueError, "outside"):
            self.index.target(0, 5)
        with self.assertRaisesRegex(ValueError, "prediction differs"):
            self.index.target(0, 1, expected_label="IMPOSSIBLE")
        with self.assertRaisesRegex(ValueError, "split"):
            subset = NERDataset(self.dev.sentences[:1], self.dev.tags[:1], "subset")
            DocumentWindowIndex(self.model, self.tokenizer, subset, self.manifest)
        with self.assertRaisesRegex(ValueError, "segmentation/windowing"):
            wrong = {**self.manifest, "evaluation": {"segmentation": "sentence"}}
            DocumentWindowIndex(self.model, self.tokenizer, self.dev, wrong)
        with self.assertRaisesRegex(ValueError, "omitted"):
            omitted = NERDataset([["alpha", " "]], [["O", "O"]], "omitted")
            wrong = {**self.manifest, "splits": {"dev": fingerprint(omitted)}}
            DocumentWindowIndex(self.model, self.tokenizer, omitted, wrong)

    def test_verified_local_fixture_smoke_and_frozen_bundle_gate(self):
        from data_loader import NERDataset
        from explainers.document_window import DocumentWindowIndex
        from run_artifacts import fingerprint, load_transformer_bundle, write_json, write_manifest
        from smoke_document_window import require_original_bundle, smoke, main
        root = Path(self.tmp.name) / "fixture"
        root.mkdir()
        self.model.save_pretrained(root / "checkpoint", safe_serialization=True)
        self.tokenizer.save_pretrained(root / "checkpoint")
        for f in ("metrics.json", "predictions.json"):
            write_json(root / f, {"fixture": True})
        train = NERDataset([["alpha"]], [["O"]], "train")
        test = NERDataset([["beta"]], [["O"]], "never-run-test")
        hp = {**self.manifest["hyperparameters"], "tokenizer_length": len(self.tokenizer),
              "embedding_rows": self.model.get_input_embeddings().num_embeddings}
        write_manifest(root, model_kind="transformer", dataset="ncbi", seed=41,
                       splits={"train": fingerprint(train), "dev": fingerprint(self.dev),
                               "test": fingerprint(test)}, hyperparameters=hp,
                       evaluation=self.manifest["evaluation"])
        model, tokenizer, manifest = load_transformer_bundle(root, expected_dataset="ncbi")
        idx = DocumentWindowIndex(model, tokenizer, self.dev, manifest)
        report = smoke(idx, n_documents=2, n_samples=16, n_steps=4)
        self.assertTrue(report["complete"], report)
        self.assertEqual(report["scored"], 6)
        self.assertEqual(report["failed"], 0)
        self.assertFalse(smoke(idx, n_documents=3, n_samples=16, n_steps=4)["complete"])
        self.assertTrue(all(not r["signed"] for r in report["coverage"] if r["method"] == "attention"))
        # Production CLI must never accept this synthetic model as official.
        with self.assertRaisesRegex(ValueError, "not the original"):
            require_original_bundle(manifest, root, self.dev)
        dev = root / "dev.iob"
        dev.write_text("alpha\tB-DISEASE\n")
        receipt = root / "receipt.json"
        self.assertEqual(main(["--checkpoint", str(root), "--dev", str(dev), "--out", str(receipt)]), 2)
        self.assertFalse(json.loads(receipt.read_text())["complete"])
        self.assertIn("not the original", json.loads(receipt.read_text())["setup_error"])
