# Supported environments and verification

Use separate virtual environments for core evaluation, TensorFlow, and
transformer/explanation work. The tested neural runtime is CPython 3.11 on
Linux x86_64 CPU. Core CI also targets Python 3.12. Apple Silicon, Windows
and GPU installations need platform-specific verification before being
claimed as supported. GPU hardware is optional; full training can be slow on CPU.

From the repository root:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For recurrent models, create a separate environment and install:

```sh
python -m pip install -r requirements/tensorflow.txt
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 python -m unittest discover -s tests -v
```

For transformer training and explanations, use another environment:

```sh
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/transformers.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m unittest discover -s tests -v
```

The CPU wheel's local version suffix satisfies the torch pin. For GPU use,
select the appropriate PyTorch wheel separately and validate that runtime.
The optional test classes skip when their framework is absent. CI installs
the relevant framework explicitly, so a missing required framework fails
its import step instead of silently turning a neural job into skipped tests.

`requirements/locks/*-py311-linux.txt` record complete installed environments
used for verification. The transformer lock references the CPU torch wheel;
install that wheel with the command above before applying its lock. Locks are
platform-specific; the smaller manifests declare the supported direct packages.
`requirements/legacy-2022.txt` preserves the old environment record solely for
historical provenance. It is not a supported install path. In particular,
legacy ELI5 scripts have not been made compatible by installing the new stack;
the LIME migration is tracked separately.

The offline neural tests construct tiny random models and tokenizers locally.
They do not download pretrained weights or datasets and do not establish
corpus-level quality. Real BioBERT/PubMedBERT training needs an authorized local
checkpoint or access to the model provider. Large benchmarks remain an explicit
manual activity after correctness fixes, never a default PR job.
