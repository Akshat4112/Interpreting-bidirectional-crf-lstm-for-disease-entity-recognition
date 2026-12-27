'''Held-out Naive Bayes baseline CLI. Original author: Akshat Gupta.'''

import argparse
import hashlib
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

from data_loader import load_iob
from NaiveBayes import NaiveBayes


def run_baseline(train_path, test_path, *, entity="DISEASE", segment="sentence", predictions_out=None):
    from Evaluation import evaluate

    start = time.perf_counter()
    train = load_iob(str(train_path), segment=segment)
    test = load_iob(str(test_path), segment=segment)
    if not train.sentences or not test.sentences:
        raise ValueError("Training and evaluation splits must be nonempty")
    if (train.sentences, train.tags) == (test.sentences, test.tags):
        raise ValueError("Refusing identical normalized train and evaluation splits")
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
    if predictions_out is not None:
        out = Path(predictions_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Labels only: no document text is embedded in this artifact.
        with out.open("x", encoding="utf-8") as handle:
            for i, (gold, pred) in enumerate(zip(test.tags, predictions)):
                handle.write(json.dumps({"sequence_index": i, "gold": gold, "predicted": pred}) + "\n")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "model": "word-naive-bayes", "entity": entity,
        **{key: metrics[key] for key in ("precision", "recall", "f1")},
        "segment": segment, "deterministic": True,
        "code_commit": commit, "python": platform.python_version(),
        "dependencies": {key: version(key) for key in ("seqeval", "scikit-learn", "numpy")},
        "runtime_seconds": time.perf_counter() - start,
        "train_sequences": len(train.sentences), "test_sequences": len(test.sentences),
        "predictions_path": None if predictions_out is None else str(predictions_out),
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
    parser.add_argument("--segment", choices=["sentence", "document"], default="sentence")
    parser.add_argument("--predictions-out", type=Path, help="New JSONL path for aligned gold/predicted label sequences")
    args = parser.parse_args(argv)
    result = run_baseline(args.train, args.test, entity=args.entity, segment=args.segment, predictions_out=args.predictions_out)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
