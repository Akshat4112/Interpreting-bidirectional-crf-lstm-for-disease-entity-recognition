from pathlib import Path
import contextlib
import csv
import io
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from Explainer import NERExplainerGenerator
from explainers.local_surrogate import positional_lime
from run_disagreement_study import checkpoint_routes, faithfulness_masks, pair_rows, run, seed_sample, summarize


class FakeRecurrent:
    def predict(self, x, verbose=0):
        p = np.zeros((*x.shape, 2), dtype=float)
        # Repeated words have distinct position effects; second weight negative.
        v = 0.4 + (x[:, 0] == 2)*0.3 - (x[:, 1] == 2)*0.2
        p[:, :, 1] = v[:, None]
        p[:, :, 0] = 1 - p[:, :, 1]
        return p


class FakeSentence:
    def __init__(self, model, tok, words, target_idx, max_length):
        self.words = words
        self.target = SimpleNamespace(label=model, label_id=1)
    def explain(self, method, **kwargs):
        if method == "ig" and self.target.label == "FAIL":
            raise ValueError("fixture failure")
        return {"lime": [1., -2., 3.], "ig": [1., -1., 2.], "attention": [.2, .4, .5]}[method]
    def score_masks(self, masks):
        return 0.1 + np.asarray(masks).dot(np.array([0.1, 0.2, 0.3]))


class ExplanationTests(unittest.TestCase):
    def test_positions_labels_signed_weights_and_rejection(self):
        e = NERExplainerGenerator(FakeRecurrent(), {"PAD": 0, "UNK": 1, "same": 2},
                                  {"O": 0, "|B-DISEASE\n": 1}, 3)
        score = e.explain(["same", "same"], 1, "B-DISEASE")
        self.assertAlmostEqual(score[0], 0.3, places=2)
        self.assertAlmostEqual(score[1], -0.2, places=2)
        self.assertEqual(score, e.explain(["same", "same"], 1, "|B-DISEASE\n"))
        e.model = SimpleNamespace(predict=lambda x, verbose=0: np.zeros(x.shape))
        with self.assertRaisesRegex(ValueError, "CRF IDs"):
            e.explain(["same", "same"], 1, "B-DISEASE")

    def test_surrogate_rejects_nonprobability(self):
        with self.assertRaises(ValueError):
            positional_lime(2, lambda masks: np.full(len(masks), np.nan))

    def test_routes_and_sampling(self):
        routes = checkpoint_routes(["ncbi=/a", "conll2003=/b"], ["ncbi", "conll2003"])
        self.assertEqual(routes["conll2003"], "/b")
        with self.assertRaises(ValueError):
            checkpoint_routes(["ncbi=/a"], ["ncbi", "bc5cdr"])
        with self.assertRaises(ValueError):
            checkpoint_routes(["ncbi=/a", "bc5cdr=/a"], ["ncbi", "bc5cdr"])
        self.assertEqual(seed_sample(20, 6, 12), seed_sample(20, 6, 12))
        self.assertEqual(len(set(seed_sample(20, 6, 12))), 6)

    def test_faithfulness_fixed_positions_and_sign_policy(self):
        s = FakeSentence("OK", None, ["a", "a", "b"], 0, 192)
        r = faithfulness_masks(s, [1, -2, 3])
        self.assertAlmostEqual(r["original_probability"], .7)
        self.assertAlmostEqual(r["baseline_probability"], .1)
        self.assertGreater(r["insertion_auc"], r["deletion_auc"])
        rows = pair_rows({"lime": [1,-2,3], "ig": [-1,2,3], "attention": [1,2,3]}, 9)
        for row in rows:
            if row["metric"].startswith("sign"):
                self.assertNotIn("attention", (row["method_a"], row["method_b"]))

    def test_aggregate_domains_buckets_and_failures(self):
        rows = [{"dataset": a, "bucket": b, "value": v, "valid": valid}
                for a,b,v,valid in [("ncbi","all",1,True),("conll","all",0,True),
                                    ("ncbi","high_oov",.5,True),("ncbi","all",None,False)]]
        report = {(r["dataset"],r["bucket"]): r for r in
                  summarize(rows, ["dataset","bucket"], ["value"])}
        self.assertEqual(report["ncbi","all"]["mean_value"], 1)
        self.assertEqual(report["conll","all"]["mean_value"], 0)
        self.assertEqual(report["ncbi","all"]["failed_or_undefined"], 1)

    def test_driver_writes_outputs_and_nonzero_failure(self):
        ds = SimpleNamespace(sentences=[["A","A","B"]]*3, tags=[["B-DISEASE","I-DISEASE","O"]]*3)
        def loader(name):
            return {"train": ds, "test": ds}
        calls = []
        def checkpoints(path, dataset, test):
            calls.append((path, dataset))
            return ("OK" if dataset=="ncbi" else "FAIL"), None, {"fixture": True}
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(datasets=["ncbi","conll2003"], methods=["lime","ig","attention"],
                   out_dir=tmp, checkpoints={"ncbi":"/a","conll2003":"/b"}, n_sentences=2, seed=2,
                   max_length=192, lime_samples=24, ig_steps=5, max_failure_rate=0)
            with contextlib.redirect_stdout(io.StringIO()):
                result = run(args, checkpoint_loader=checkpoints, dataset_loader=loader,
                             sentence_factory=FakeSentence)
            self.assertEqual(result, 2)
            self.assertEqual(calls, [("/a","ncbi"),("/b","conll2003")])
            with open(Path(tmp)/"coverage.csv") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(sum(r["status"]=="failed" for r in rows), 2)
            with open(Path(tmp)/"faithfulness_long.csv") as f:
                rows = list(csv.DictReader(f))
            self.assertTrue(any(r["valid"]=="True" and r["deletion_auc"] for r in rows))
            with open(Path(tmp)/"sampled_sentences.csv") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 4)


try:
    import torch
    import captum
    import transformers
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional transformer stack unavailable")
class TransformerExplanationTests(unittest.TestCase):
    def test_tiny_local_model_fixed_target_and_masking(self):
        from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast
        from explainers.same_model import TransformerSentence

        torch.manual_seed(4)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            vocab = Path(tmp)/"vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nalpha\nbeta\n##s\n")
            tok = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
            model = BertForTokenClassification(BertConfig(
                vocab_size=8, hidden_size=8, intermediate_size=16,
                num_hidden_layers=1, num_attention_heads=2,
                num_labels=3, id2label={0:"O",1:"B-DISEASE",2:"I-DISEASE"},
                max_position_embeddings=32, attn_implementation="eager"))
            sentence = TransformerSentence(model, tok, ["alpha","betas","alpha"], 1,
                                           max_length=16)
            self.assertEqual(len(sentence.positions[1]), 2)
            self.assertEqual(sentence.target.word_idx, 1)
            label = sentence.target.label_id
            scores = sentence.score_masks([[True,True,True], [False,False,False],
                                           [True,False,True]])
            self.assertEqual(len(scores), 3)
            for method in ("lime","ig","attention"):
                result = sentence.explain(method, n_samples=16, n_steps=4)
                self.assertEqual(len(result), 3)
                self.assertTrue(np.isfinite(result).all())
                self.assertEqual(sentence.target.label_id, label)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                TransformerSentence(model,tok,["alpha","betas","alpha"],1,max_length=3)


if __name__ == "__main__":
    unittest.main()
