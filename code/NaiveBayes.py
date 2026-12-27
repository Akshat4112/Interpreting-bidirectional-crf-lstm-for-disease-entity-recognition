'''Smoothed word-level Naive Bayes baseline. Author: Akshat Gupta.'''

from collections import Counter
import math


class NaiveBayes:
    """Independent token classifier retaining legacy disease/gene APIs.

    Likelihoods use training words only, with an unknown-word bucket and
    add-one smoothing. This baseline does not impose BIO constraints.
    """

    def _train(self, words, tags, entity):
        words, tags = list(words), list(tags)
        if not words or len(words) != len(tags):
            raise ValueError("Training words/tags must be nonempty and aligned")
        labels = (f"B-{entity}", f"I-{entity}", "O")
        clean = [tag.strip().lstrip("|") for tag in tags]
        if any(tag not in labels for tag in clean):
            raise ValueError(f"Expected labels from {labels}")
        if any(not isinstance(word, str) or not word for word in words):
            raise ValueError("Training words must be nonempty strings")
        self.entity = entity
        self.vocabulary = set(words)
        self.features, self.unknown, self.priors = {}, {}, {}
        classes = Counter(clean)
        for key, label in zip(("B", "I", "O"), labels):
            counts = Counter(w for w, t in zip(words, clean) if t == label)
            denominator = classes[label] + len(self.vocabulary) + 1
            self.features[key] = {
                word: math.log((counts[word] + 1) / denominator)
                for word in self.vocabulary
            }
            self.unknown[key] = math.log(1 / denominator)
            self.priors[key] = math.log((classes[label] + 1) / (len(words) + 3))
        self.priori_B, self.priori_I, self.priori_O = (
            self.priors[key] for key in ("B", "I", "O")
        )

    def _predict(self, value, entity):
        if not hasattr(self, "features") or self.entity != entity:
            raise ValueError(f"Train the {entity} classifier before prediction")
        words = [value] if isinstance(value, str) else list(value)
        if not words or any(not isinstance(w, str) or not w for w in words):
            raise ValueError("Prediction requires nonempty word strings")
        scores = {
            key: self.priors[key] + sum(
                self.features[key].get(word, self.unknown[key]) for word in words
            )
            for key in ("B", "I", "O")
        }
        best = max(scores, key=scores.get)
        return "|O\n" if best == "O" else f"|{best}-{entity}\n"

    def MultinomialNBTrain(self, X, y):
        self._train(X, y, "DISEASE")

    def MultinomialNBTest(self, X):
        return self._predict(X, "DISEASE")

    def MultinomialNBTrainGene(self, X, y):
        self._train(X, y, "PROTEIN")

    def MultinomialNBTestGene(self, X):
        return self._predict(X, "PROTEIN")
