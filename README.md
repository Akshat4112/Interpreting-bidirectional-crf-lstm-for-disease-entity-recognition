# Interpreting BiLSTM-CRF Models for Disease Entity Recognition

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](docs/environments.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e)](LICENSE)
[![Status: research preview](https://img.shields.io/badge/Status-research_preview-8b5cf6)](#research-status)

**Biomedical NER · sequence modeling · interpretable machine learning**

Research code for biomedical named entity recognition and the interpretation
of sequence-labeling predictions. Developed by **Akshat Gupta and Silvia
Cunico**, supervised by **Prof. Roman Klinger, University of Stuttgart**.

The project explores word-level Naive Bayes, BiLSTM, BiLSTM-CRF and biomedical
transformer baselines. Its explanation experiments investigate token
attribution and agreement between explanation methods.

<a id="research-status"></a>
**Status: research preview; official NCBI benchmark complete (10/10 runs).**
The frozen, corrected models have verified held-out entity-level results.
Explanation experiments and independent-domain validation remain separate research work.
Historical accuracy values and checkpoints must not be interpreted as
held-out entity-level F1 results for the current implementation.

## Task and evaluation

![BIO tagging example showing one disease entity across three tokens](docs/assets/bio-tagging.svg)

| Label | Meaning | Example |
| --- | --- | --- |
| `B-DISEASE` | First token of a disease mention | sporadic |
| `I-DISEASE` | Continuation of the same mention | T-cell, leukaemia |
| `O` | Outside a disease mention | The, patient, has |

The evaluator uses **strict IOB2 entity-level micro precision, recall and
F1** through seqeval. Token-level reports are diagnostic and include the
background `O` class; they are not substitutes for entity-level results.

| Model | Precision (%) | Recall (%) | Entity F1 (%) | Runs |
| --- | ---: | ---: | ---: | ---: |
| Word-level Naive Bayes | 61.17 | 35.94 | 45.28 | 1 |
| BiLSTM | 70.09 ± 1.21 | 61.39 ± 3.83 | 65.39 ± 2.25 | 3 |
| BiLSTM-CRF | 68.38 ± 2.84 | 65.24 ± 2.64 | 66.75 ± 2.43 | 3 |
| BiomedBERT (PubMedBERT) | 82.22 ± 0.99 | 87.88 ± 0.27 | 84.95 ± 0.40 | 3 |

All 10 runs cover 100 official test abstracts, 24,495 tokens and 960 gold
disease mentions. Neural means ± population standard deviation (percentage
points) use seeds 41–43. Checkpoints were selected by development loss.
[Full results, exact commands and provenance](docs/benchmarks/ncbi-official-2026-12-27/README.md).

Unit tests, tiny random-model training steps and successful model reloads
establish limited functional checks. They do not measure clinical utility,
benchmark accuracy or explanation faithfulness on the real corpus.

## Model architecture

The recurrent models share an encoder. The softmax variant predicts each
position independently; the CRF variant learns transitions between tags
and uses Viterbi decoding for a sequence prediction. CRF transitions are
learned scores, not hard BIO legality constraints.

```mermaid
flowchart TD
    W["Word tokens"] --> E["Word embeddings"]
    E --> L["Bidirectional LSTM"]
    L --> D["Per-token tag scores"]
    D --> S["Softmax"]
    D --> C["Linear-chain CRF"]
    S --> T["BIO tag sequence"]
    C --> T
```

Naive Bayes is an independent-word reference baseline. BioBERT/PubMedBERT
use a separate PyTorch/Transformers token-classification pipeline; they do
not share the recurrent encoder shown above.

## Evaluation workflow

Training and held-out evaluation use separate splits. Model outputs are
mapped back to complete original token sequences before entity scoring.
The recurrent and transformer entry points select checkpoints on development data; the frozen benchmark evaluates those selected checkpoints on held-out data.

```mermaid
flowchart TD
    F["BIO corpus files"] --> R["Read and normalize tags"]
    R --> A["Training split"]
    R --> B["Held-out test split"]
    A --> M["Fit selected model"]
    M --> P["Predict test tokens"]
    B --> P
    P --> J["Restore word and sequence alignment"]
    J --> Q["Strict IOB2 entity precision, recall and F1"]
```

Recurrent chunks and transformer overflow windows preserve coverage. Their
boundaries can change available context, so benchmark results must record
the exact segmentation and window settings.

## Install

Use **Python 3.11** and separate environments for the two neural frameworks.
The tested neural platform is Linux x86_64 CPU; GPU hardware is optional.
See [environments and complete installed locks](docs/environments.md) for
setup details, platform limits and the offline smoke-test protocol.

Core evaluation and the independent-word baseline:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Install recurrent-model dependencies in a separate environment:

```sh
python -m pip install -r requirements/tensorflow.txt
```

Install transformer dependencies in another environment. For Linux CPU:

```sh
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/transformers.txt
```

The legacy 2022 dependency dump is retained for historical provenance under
`requirements/legacy-2022.txt`; it is not the supported installation path.
Old ELI5 scripts require migration before use with the new environments.

## Data and provenance

The supplied disease files are identified by the original project as an
NCBI Disease conversion, under `data/ner-disease/{train,dev,test}.iob`.
The loader accepts tab-separated token/tag pairs, strips the original
leading `|` from tags, and preserves blank-delimited blocks. Its sentence
mode additionally splits on period tokens. These derived boundaries must
be recorded when comparing results with other implementations.

The precise upstream revision, conversion process and redistribution terms
of the supplied disease and gene files still need verification. The MIT
license covers this project's code; it does not establish third-party
dataset or model licensing. BC5CDR and CoNLL-2003 are not supplied: obtain
appropriate authorized data and verify its terms before use. A pinned, source-verified official NCBI conversion path now exists independently of those historical files. See [official benchmark preflight](docs/official-benchmark-protocol.md) and [input manifest](docs/ncbi-official-preflight.json). It removes one exact training duplicate, retains all test documents, and records the explicit train-only annotation discrepancies.

Keep official development data separate for model/checkpoint selection and
reserve test data for the final frozen evaluation. The recurrent and transformer entry points select their checkpoint on the
official development split, then score the saved checkpoint once on test data.
The complete frozen benchmark is documented in the
[execution report](docs/benchmarks/ncbi-official-2026-12-27/README.md).
Use that exact protocol, not the historical examples below, to reproduce
the reported results.

## Run the baselines

Run commands from the repository root unless a block explicitly changes
directory. To inspect supported flags without starting training:

```sh
python code/main_NB.py --help
python code/main_NN.py --help
python code/multi_seed_runner.py --help
python code/train_biobert.py --help
```

Word-level Naive Bayes, with metrics, coverage and input SHA-256 output:

```sh
python code/main_NB.py --out models/nb-metrics.json
# For the final frozen official run, pass the verified train/test paths and --segment document.
```

The baseline predicts words independently and does not enforce BIO sequence
constraints. Gene mode requires explicit gene paths and `--entity PROTEIN`.

BiLSTM and BiLSTM-CRF, in the TensorFlow environment:

```sh
cd code
python main_NN.py --model bilstm --epochs 20 --seed 42
python main_NN.py --model bilstm_crf --epochs 20 --seed 42
python multi_seed_runner.py --model bilstm_crf --seeds 41 42 43 --epochs 20
```

`main_NN.py` supports `ncbi` and `bc5cdr`, and accepts **`--seed`** (singular).
Multiple seeds belong to **`multi_seed_runner.py --seeds`**. There is no
`main_NN.py --dataset conll2003` mode. BC5CDR requires prepared
`data/bc5cdr/{train,dev,test}.tsv` files with matching labels.

PubMedBERT fine-tuning, in the transformer environment:

```sh
cd code
python train_biobert.py \
  --train ../data/ner-disease/train.iob \
  --dev ../data/ner-disease/dev.iob \
  --test ../data/ner-disease/test.iob \
  --model microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \
  --epochs 4 --batch-size 16 --seed 42 \
  --output-dir ../models/pubmedbert-seed42
```

A pretrained-model identifier requires access to the model provider unless
already cached; `--model` can instead point to an authorized local model.
The transformer currently selects its checkpoint by development loss.
Do not tune hyperparameters against the test metrics.

Recurrent windows and transformer overflow windows require the full-token
coverage fix in PR #20. Short windows limit context at their boundaries;
coverage preservation alone does not establish unchanged model quality.
New runs write immutable-name bundles with checkpoint-specific encoder or
tokenizer, manifests, normalized split fingerprints and predictions. See
[run bundle documentation](docs/run-bundles.md); use the exact manifest
path, not a legacy weight-file glob. The fixed-target explanation driver accepts only verified transformer bundles; historical explanation implementations remain unsupported.

## Explanation experiments and remaining work

Explanation modules are experimental. The fixed-target study uses one
verified transformer checkpoint per dataset, position-dependent local
surrogate scores, Integrated Gradients and unsigned attention diagnostics.
See [explanation protocol and output schema](docs/explanation-study.md).
The driver requires checkpoint-specific provenance bundles (#11) and
authorized local datasets; it is not evidence of full-corpus results.

The same-checkpoint protocol, domain-specific summaries, explicit failures
and faithfulness outputs address the engineering concerns in #7, #8 and #12.
The verified held-out NCBI benchmark is separate from explanation evaluation.
An independent-domain statistical explanation protocol remains unexecuted.

The earlier GALE goal is historical project scope, not a verified working
implementation. Attention weights alone do not establish causal feature
importance. Any published explanation comparison must state its model,
fixed target, tokenization, sign convention, failure/coverage accounting
and faithfulness protocol.

## Repository map

| Path | Purpose |
| --- | --- |
| `code/data_loader.py` | BIO readers and label normalization |
| `code/Evaluation.py` | Strict entity-level evaluation |
| `code/main_NB.py` | Independent-word baseline |
| `code/Train.py`, `code/crf_layer.py` | Recurrent training and CRF |
| `code/train_biobert.py` | Transformer fine-tuning |
| `code/explainers/` | Experimental saliency metrics and adapters |
| `tests/` | Synthetic regressions and optional-framework smoke tests |
| `requirements/` | Dependency manifests and platform-specific locks |
| `archive/` | Historical implementations |

Report reproducible problems or proposed research changes through
[GitHub issues](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/issues).
Include the commit, environment, exact command and a small non-sensitive
example where possible. See [LICENSE](LICENSE) for the code license.
