# Official NCBI Disease benchmark — completed 27 December 2026

**Verified: 10/10 runs, 100 held-out abstracts, 24,495 tokens and 960 gold mentions per run.**
This is the aggregate report for issue #16, based on the clean training commit
`26195038f9ceb982b2ecc46c7207c32322ed8043`. Both original authors and the
original supervision are credited in the project README.

## Results

Strict IOB2 entity-level micro precision, recall and F1, independently recomputed
from saved gold/prediction sequences. Percentages; neural averages are over all
three seeds, with population standard deviation (percentage points).

| Model | Precision (%) | Recall (%) | Entity F1 (%) | Runs |
| --- | ---: | ---: | ---: | ---: |
| Word-level Naive Bayes | 61.17 | 35.94 | 45.28 | 1 |
| BiLSTM | 70.09 ± 1.21 | 61.39 ± 3.83 | 65.39 ± 2.25 | 3 |
| BiLSTM-CRF | 68.38 ± 2.84 | 65.24 ± 2.64 | 66.75 ± 2.43 | 3 |
| BiomedBERT (PubMedBERT) | 82.22 ± 0.99 | 87.88 ± 0.27 | 84.95 ± 0.40 | 3 |

| Model | Seed | Precision (%) | Recall (%) | F1 (%) | TP / FP / FN | Elapsed (s) | Selected |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Naive Bayes | — | 61.17 | 35.94 | 45.28 | 345 / 219 / 615 | 0.42 | — |
| BiLSTM | 41 | 68.40 | 60.21 | 64.04 | 578 / 267 / 382 | 218.55 | 10 |
| BiLSTM | 42 | 71.19 | 57.40 | 63.55 | 551 / 223 / 409 | 229.43 | 8 |
| BiLSTM | 43 | 70.69 | 66.56 | 68.56 | 639 / 265 / 321 | 211.46 | 13 |
| BiLSTM-CRF | 41 | 71.51 | 65.10 | 68.16 | 625 / 249 / 335 | 233.00 | 11 |
| BiLSTM-CRF | 42 | 64.64 | 62.08 | 63.34 | 596 / 326 / 364 | 238.71 | 13 |
| BiLSTM-CRF | 43 | 68.97 | 68.54 | 68.76 | 658 / 296 / 302 | 220.46 | 13 |
| BiomedBERT | 41 | 81.27 | 88.12 | 84.56 | 846 / 195 / 114 | 2229.90 | checkpoint-132 |
| BiomedBERT | 42 | 83.58 | 87.50 | 85.50 | 840 / 165 / 120 | 2177.98 | checkpoint-132 |
| BiomedBERT | 43 | 81.80 | 88.02 | 84.80 | 845 / 188 / 115 | 2122.31 | checkpoint-132 |

[Machine-readable results](results.json) contain the full-precision values,
per-run software and artifact SHA-256 digests, frozen source and corpus
identities, and selected checkpoints. Times are recorded elapsed times for
each run, not throughput comparisons under equal resource allocations.

## Frozen protocol and provenance

- Source: `26195038f9ceb982b2ecc46c7207c32322ed8043`, clean tree.
- The [official preflight](../../official-benchmark-protocol.md) specifies
  the NCBI publisher archives, exact hashes, fixed text-only tokenization,
  training-only annotation exceptions, duplicate removal and disjoint
  splits: 592 train / 100 dev / 100 test abstracts. The frozen manifest's
  nested `benchmark_status: not_run` records the state **before training**;
  the new aggregate report records completion.
- Whole-abstract segmentation; all original tokens restored before strict
  IOB2 scoring. Transformer coverage was verified at 1,055/184/191 windows.
- Deterministic independent-word Naive Bayes, and seeds 41, 42, 43 for each
  neural architecture. Recurrent: 20 epochs, batch 32, max length 114,
  vocabulary cap 5,000, learning rate 0.001. Transformer: 4 epochs, batch 16,
  window 192, learning rate 0.00003. Checkpoints selected by minimum
  official dev loss; no test-based tuning.
- Linux x86_64 CPU, AMD EPYC 9V45, 9 logical CPUs available, no CUDA.
  Actual dependency snapshots: [TensorFlow](tf-installed.txt) and
  [Transformers](transformers-installed.txt); exact hashes in the
  [frozen plan](frozen-execution.json).
- Pinned [Microsoft BiomedBERT abstract + fulltext model](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext/tree/e1354b7a3a09615f6aba48dfad4b7a613eef7062)
  revision `e1354b7a3a09615f6aba48dfad4b7a613eef7062` (MIT model card).
  [Original files and SHA-256 values](pretrained-files.json) and the
  verified safetensors conversion digest are in the results.
- Initial transformer seed 41 terminated with host exit 137 after one
  training step; no dev selection or held-out result. The failed attempt
  was retained separately. All three successful transformer runs used
  identical non-reentrant activation checkpointing to reduce memory,
  preserving RNG state. This was an execution-only amendment, not a
  change to any frozen model/training/selection hyperparameter.
  [Runtime amendment](runtime-amendment.json) records the wrapper and
  failed-log digests. The exact wrapper is included here.
- The earlier draft report used an alternative executor layout and partial
  observations. This report supersedes that checkpoint; it uses only the
  ten independently verified runs from the completed execution. The
  generic `code/benchmark_report.py` helper is for the earlier layout;
  `validate_results.py` is the checker actually used here.

## Reproduce the completed execution

Create an isolated workspace with the following structure; the training checkout
must remain clean and separate from the report scripts. Obtain the publisher's
three archives as described in the official preflight. Use Python 3.11.18,
install the exact dependency snapshots in separate environments, and install
the CPU torch wheel from the official PyTorch CPU wheel index before the
transformer requirements. Do not copy model weights or corpus into Git.

```bash
# From a fresh execution directory (not the repository):
ROOT="$PWD"
mkdir -p "$ROOT/artifacts/bundles" "$ROOT/pretrained" "$ROOT/pretrained-safe"
git clone https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition.git "$ROOT/repo"
git -C "$ROOT/repo" checkout 26195038f9ceb982b2ecc46c7207c32322ed8043
# Set TF_PY and HF_PY to absolute Python executables from the two environments.
# Copy the report's frozen-execution.json to artifacts/frozen-plan.json.
# Copy pretrained-files.json into artifacts and both installed-package snapshots
# as tensorflow-environment.txt and transformer-environment.txt.
# Copy transformer_memory_safe.py and validate_results.py next to repo/.
cd "$ROOT/repo"
"$TF_PY" code/prepare_official_ncbi.py --archives "$ROOT/archives" --out "$ROOT/official"
"$TF_PY" code/main_NB.py --train "$ROOT/official/train.iob" \
  --test "$ROOT/official/test.iob" --segment document \
  --out "$ROOT/artifacts/nb.json" --predictions-out "$ROOT/artifacts/nb-predictions.jsonl"
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 PYTHONUNBUFFERED=1
# Each family ran sequentially over seeds; the two families ran concurrently.
for model in bilstm bilstm_crf; do
  for seed in 41 42 43; do
    "$TF_PY" code/main_NN.py --model "$model" --dataset ncbi \
      --data-root "$ROOT/official" --segment document --epochs 20 \
      --batch-size 32 --max-len 114 --vocab-size 5000 --seed "$seed" \
      --save-dir "$ROOT/artifacts/bundles" --out "$ROOT/artifacts/$model-seed$seed.json"
  done
done
```

Download the five source files listed in `pretrained-files.json` into
`pretrained/` using the pinned URLs; verify every SHA-256 before loading.
The original PyTorch file was read using `torch.load(..., weights_only=True,
map_location="cpu")`; contiguous CPU tensors were saved to safetensors with
metadata `{"format":"pt"}`. The converted file SHA-256 and exact 208 tensor
roundtrip comparison are recorded in [results.json](results.json).
Copy the config, vocab, tokenizer config and license into `pretrained-safe/`
alongside the verified `model.safetensors`.

```bash
# After both recurrent families finish; use the verified local model.
export HF_HOME="$ROOT/hf-cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=7 MKL_NUM_THREADS=7 OPENBLAS_NUM_THREADS=1
for seed in 41 42 43; do
  "$HF_PY" "$ROOT/transformer_memory_safe.py" --dataset ncbi \
    --train "$ROOT/official/train.iob" --dev "$ROOT/official/dev.iob" \
    --test "$ROOT/official/test.iob" --segment document \
    --model "$ROOT/pretrained-safe" \
    --revision e1354b7a3a09615f6aba48dfad4b7a613eef7062 \
    --epochs 4 --batch-size 16 --learning-rate 3e-5 --max-length 192 \
    --seed "$seed" --output-dir "$ROOT/artifacts/bundles"
done
```

For checking the complete execution, `validate_results.py` expects the
original frozen plan, local run bundles, official data files, and source
metadata `pretrained-files.json`, `safetensors-conversion.json` and
`transformer-coverage-preflight.json` in `artifacts/` (the last two are
included under those exact names here). Run with assertions enabled:

```bash
"$TF_PY" "$ROOT/validate_results.py" --out "$ROOT/artifacts/aggregate-verified.json"
```

The checker independently recomputes strict entity metrics, matches the exact
official converted split fingerprints, validates manifest hashes, verifies
frozen hyperparameters/source/seed and requires all ten runs; it does not
rerun inference. The final JSON additionally includes integer entity counts
derived from the verified precision and recall and the runtime amendment.
Identical results across hardware/library implementations are not guaranteed.

## Scope and limitations

This measures one corpus/conversion and fixed protocol. The CRF mean is
higher than the LSTM mean in this run suite, but no significance claim is
made. These results do not establish clinical utility, explainability
faithfulness, generalization to other biomedical domains, or comparison
against published results using different conversion/tokenization. The
explanation study and independent-domain evaluation remain pending.
No raw or derived corpus, predictions, checkpoints, weights or execution
logs are redistributed here. Historical token-level accuracy is not the
new entity-level benchmark.

Cite Doğan, Leaman & Lu, *NCBI Disease Corpus: A Resource for Disease Name
Recognition and Concept Normalization* (2014), and the upstream model
authors when using these results.
