import importlib
import io
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from NaiveBayes import NaiveBayes
from Preprocess import Preprocess


class NaiveBayesTests(unittest.TestCase):
    def test_reads_replace_previous_split(self):
        p = Preprocess()
        with patch("builtins.open", side_effect=[
            io.StringIO("train\t|O\n"), io.StringIO("test\t|O\n")
        ]):
            p.text_to_data("train")
            self.assertEqual(p.preprocess_data()[0], ["train"])
            p.text_to_data("test")
            self.assertEqual(p.preprocess_data(), (["test"], ["|O\n"]))

    def test_whole_words_affect_both_classifiers(self):
        for entity in ("DISEASE", "PROTEIN"):
            with self.subTest(entity=entity):
                nb = NaiveBayes()
                nb._train(["cancer"] * 10 + ["cell"] * 10 + ["the"] * 10,
                          [f"B-{entity}"] * 10 + [f"I-{entity}"] * 10 + ["O"] * 10,
                          entity)
                self.assertEqual(nb._predict("cancer", entity), f"|B-{entity}\n")
                self.assertEqual(nb._predict("cell", entity), f"|I-{entity}\n")
                self.assertEqual(nb._predict("the", entity), "|O\n")

    def test_likelihoods_include_normalized_unknown_bucket(self):
        nb = NaiveBayes()
        nb.MultinomialNBTrain(["x", "y", "z"], ["B-DISEASE", "I-DISEASE", "O"])
        for key in ("B", "I", "O"):
            self.assertAlmostEqual(sum(map(math.exp, nb.features[key].values()))
                                   + math.exp(nb.unknown[key]), 1.0)
        self.assertIn(nb.MultinomialNBTest("unseen"),
                      ["|O\n", "|B-DISEASE\n", "|I-DISEASE\n"])

    def test_invalid_training_is_rejected(self):
        for words, tags in (([], []), (["x"], []), (["x"], ["B-OTHER"])):
            with self.assertRaises(ValueError):
                NaiveBayes().MultinomialNBTrain(words, tags)

    def test_cli_import_does_not_read_or_train(self):
        with patch("builtins.open", side_effect=AssertionError("unexpected read")):
            importlib.import_module("main_NB")


if __name__ == "__main__":
    unittest.main()
