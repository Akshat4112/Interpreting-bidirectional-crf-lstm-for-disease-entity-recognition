'''Held-out Naive Bayes baseline CLI. Original author: Akshat Gupta.'''

import argparse
import hashlib
import json
from pathlib import Path

from data_loader import load_iob
from NaiveBayes import NaiveBayes


def run_baseline(train_path, test_path, *, entity="DISEASE"):
    from Evaluation import evaluate

    train = load_iob(str(train_path))
    test = load_iob(str(test_path))
    nb = NaiveBayes()
    nb._train(
        [w for sentence in train.sentences for w in sentence],
        [t for sentence in train.tags for t in sentence], entity,
    )
    predictions = [
        [nb._predict(word, entity).strip().lstrip("|") for word in sentence]
        for sentence in test.sentences
    ]
    metrics = evaluate(test.tags, predictions)
    return {
        "model": "word-naive-bayes", "entity": entity,
        **{key: metrics[key] for key in ("precision", "recall", "f1")},
        "train_tokens": sum(map(len, train.sentences)),
        "test_tokens": sum(map(len, test.sentences)),
        "predicted_tokens": sum(map(len, predictions)),
        "data_sha256": {
            split: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for split, path in (("train", train_path), ("test", test_path))
        },
        "evaluation": "seqeval strict IOB2 entity micro",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path(__file__).resolve().parents[1] / "data"
    parser.add_argument("--train", type=Path, default=data / "ner-disease/train.iob")
    parser.add_argument("--test", type=Path, default=data / "ner-disease/test.iob")
    parser.add_argument("--entity", choices=["DISEASE", "PROTEIN"], default="DISEASE")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = run_baseline(args.train, args.test, entity=args.entity)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
