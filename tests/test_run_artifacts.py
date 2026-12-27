from pathlib import Path
import tempfile
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from data_loader import NERDataset
from run_artifacts import (new_run_dir, write_json, split_fingerprints,
                           write_manifest, validate_manifest)


def ds(word, name):
    return NERDataset([[word, "is", "a", "symptom"]],
                      [["B-DISEASE", "O", "O", "O"]], name)


class ArtifactTests(unittest.TestCase):
    def make_bundle(self, parent, seed):
        run = new_run_dir(parent, "bilstm", seed)
        (run / "model.keras").write_bytes(b"fixture")
        for file in ("encoder.json", "metrics.json", "predictions.json"):
            write_json(run / file, {"seed": seed})
        write_manifest(run, model_kind="bilstm", dataset="synthetic",
                       splits=split_fingerprints(train=ds("a", "train"),
                                                 dev=ds("b", "dev"), test=ds("c", "test")),
                       seed=seed, hyperparameters={}, evaluation={})
        return run

    def test_isolation_tamper_detection_and_explicit_output(self):
        with tempfile.TemporaryDirectory() as parent:
            a = self.make_bundle(parent, 42)
            b = self.make_bundle(parent, 42)
            self.assertNotEqual(a, b)
            self.assertEqual(validate_manifest(a, "bilstm", "synthetic")["seed"], 42)
            for args in (("bilstm_crf", "synthetic"), ("bilstm", "different")):
                with self.assertRaises(ValueError):
                    validate_manifest(a, *args)
            with self.assertRaises(FileExistsError):
                write_json(a / "encoder.json", {})
            (a / "encoder.json").write_text("different encoder")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                validate_manifest(a)
            validate_manifest(b)
            (b / "model.keras").unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                validate_manifest(b)

    def test_identical_split_rejected(self):
        with self.assertRaisesRegex(ValueError, "identical normalized data"):
            split_fingerprints(train=ds("a", "train"), test=ds("a", "test"))

    def test_file_and_glob_rejected(self):
        with tempfile.TemporaryDirectory() as parent:
            run = self.make_bundle(parent, 1)
            for path in (run / "model.keras", Path(parent) / "*"):
                with self.assertRaises(ValueError):
                    validate_manifest(path)


try:
    import tensorflow as tf
except ImportError:
    tf = None


@unittest.skipIf(tf is None, "TensorFlow optional environment is not installed")
class RecurrentBundleTests(unittest.TestCase):
    def test_reserved_literal_does_not_mask_real_token(self):
        from Train import Encoder
        corpus = ds("PAD", "train")
        encoder = Encoder(max_len=5).fit(corpus)
        x, _ = encoder.transform(corpus)
        self.assertEqual(encoder.word2idx["PAD"], 0)
        self.assertEqual(x[0][0], encoder.word2idx["UNK"])
        self.assertEqual(x[0][-1], 0)

    def test_two_runs_roundtrip(self):
        from Train import train_and_eval
        from run_artifacts import load_recurrent_bundle, digest_file

        with tempfile.TemporaryDirectory() as parent:
            runs = []
            for name in ("bilstm", "bilstm_crf"):
                train = ds("train-" + name, "train")
                dev, test = ds("dev-" + name, "dev"), ds("test-" + name, "test")
                result = train_and_eval(train, test, dev_ds=dev, dataset="synthetic",
                                        model_kind=name, seed=3, epochs=1, segment="document",
                                        max_len=4, vocab_size=10, batch_size=1,
                                        save_dir=parent, return_predictions=True)
                loaded, encoder, manifest = load_recurrent_bundle(
                    result["run_dir"], expected_dataset="synthetic")
                x, _ = encoder.transform(test)
                raw = loaded.predict(x, verbose=0)
                pred_ids = raw.argmax(-1) if name == "bilstm" else raw
                self.assertEqual(encoder.decode_predictions(test, pred_ids), result["y_pred"])
                self.assertEqual(manifest["evaluation"]["selected_epoch"], 1)
                self.assertEqual(manifest["evaluation"]["segmentation"], "document")
                self.assertNotIn("dev-" + name, encoder.word2idx)
                self.assertEqual(result["test_tokens"], result["predicted_tokens"])
                runs.append((result["run_dir"], digest_file(Path(result["run_dir"]) / "encoder.json")))
            self.assertNotEqual(runs[0][0], runs[1][0])
            self.assertEqual(runs[0][1], digest_file(Path(runs[0][0]) / "encoder.json"))
            self.assertNotEqual(runs[0][1], runs[1][1])


try:
    import torch
    from transformers import BertTokenizerFast, BertConfig, BertForTokenClassification
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Transformer optional environment is not installed")
class TransformerBundleTests(unittest.TestCase):
    def test_local_transformer_training_produces_valid_bundle(self):
        import json
        from unittest.mock import patch
        from train_biobert import main, encode_split, predict_to_word_tags
        from run_artifacts import load_transformer_bundle
        from transformers import Trainer, TrainingArguments
        from data_loader import load_iob

        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            pretrained = root / "pretrained"
            pretrained.mkdir()
            vocab = pretrained / "vocab.txt"
            vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
                                      "a", "b", "c", "symptom"]), encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            tokenizer.save_pretrained(pretrained)
            model = BertForTokenClassification(BertConfig(
                vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16,
                num_hidden_layers=1, num_attention_heads=2, num_labels=2))
            model.save_pretrained(pretrained, safe_serialization=True)
            for split, word in (("train", "a"), ("dev", "b"), ("test", "c")):
                (root / f"{split}.iob").write_text(f"{word}\tB-DISEASE\nsymptom\tO\n")
            output = root / "runs"
            args = ["train_biobert.py", "--model", str(pretrained), "--dataset", "synthetic",
                    "--train", str(root / "train.iob"), "--dev", str(root / "dev.iob"),
                    "--test", str(root / "test.iob"), "--epochs", "1",
                    "--batch-size", "1", "--max-length", "8", "--segment", "document",
                    "--output-dir", str(output)]
            torch.set_num_threads(1)
            with patch.object(sys, "argv", args):
                main()
            run, = list(output.iterdir())
            restored, tokenizer, manifest = load_transformer_bundle(run, "synthetic")
            dataset = load_iob(root / "test.iob")
            label2id = manifest["hyperparameters"]["label2id"]
            enc = encode_split(dataset, tokenizer, label2id, 8)
            trainer = Trainer(model=restored, args=TrainingArguments(
                output_dir=str(root / "verify"), report_to=[], disable_tqdm=True))
            predictions = predict_to_word_tags(trainer, enc, dataset, tokenizer,
                                                {v: k for k, v in label2id.items()})
            persisted = json.loads((run / "predictions.json").read_text())
            self.assertEqual(persisted["y_pred"], predictions)
            self.assertEqual(manifest["evaluation"]["selection"], "minimum official dev loss")
            self.assertEqual(manifest["evaluation"]["segmentation"], "document")
            self.assertEqual(manifest["splits"]["test"]["tokens"], 2)
