# Recurrent and transformer run bundles

New training runs no longer write shared encoder pickle files or reuse the
same checkpoint directory. A successful run prints the exact path to its
`manifest.json`. The output parent may be reused, but the run directory is
named by model kind, seed and a random identifier. Recurrent commands accept
`--save-dir`; transformer commands accept `--output-dir` as a parent.
Recurrent `--out` and multiseed `--out` are optional new summary paths;
an existing path is never overwritten.

The recurrent CLI and transformer CLI require separate train, dev and test
splits. Choose `--dataset ncbi` (default) or the appropriate name to identify
the data domain. The recurrent encoder is fitted only on train; official
development loss selects the checkpoint, then test is evaluated once from
that saved model. Transformer training likewise selects by development loss.
For official PubTator-to-BIO data with one blank-delimited abstract per block,
use `--segment document` in all three neural commands. Legacy sentence
segmentation remains the default; the manifest records the chosen setting.
Pin pretrained model revisions explicitly with `--revision` for benchmark
runs; a local model can be supplied when its provenance has been verified.

A complete local run contains:

- `manifest.json`: schema version, model/dataset identity, run ID and seed,
  normalized split fingerprints and counts, hyperparameters, selection and
  segmentation protocol, installed software, git revision/dirty indication,
  SHA-256 hashes of all required artifacts.
- `model.keras` and `encoder.json` for recurrent models; `checkpoint/` with
  model safetensors, model config, and tokenizer for transformer models.
- `metrics.json`, `predictions.json` with aligned predicted and gold labels.
  The transformer `trainer/` directory is intermediate training state, not
  part of the inference artifact, and must not be loaded by explainers.

The manifest binds the normalized model inputs, not an upstream official
dataset checksum. Before a published benchmark, verify the upstream data
revision, conversion and raw SHA-256 data separately. Software versions and
a dirty-tree indicator aid reproducibility but do not establish that a run
is deterministic on all hardware. Incomplete runs lack a validated manifest.
The results and model bundles are local generated files; confirm rights before
sharing model/data artifacts. Hashes detect accidental pairing and modification;
they are not cryptographic signatures or an authorization to trust unknown
artifacts.

Use the exact run directory, not a weight filename or glob. From the `code/`
directory:

```python
from run_artifacts import load_recurrent_bundle, load_transformer_bundle
model, encoder, manifest = load_recurrent_bundle("/path/to/run", expected_dataset="ncbi")
# For a transformer:
# model, tokenizer, manifest = load_transformer_bundle("/path/to/run", expected_dataset="ncbi")
```

The loaders check expected dataset/model identity, artifacts and dimensions
before returning a compatible model and encoder/tokenizer. Legacy checkpoints
without a manifest do not provide this guarantee and should be retrained.
The multi-seed summary links the manifest and token coverage of each run.
No full-corpus metric is claimed by this change.
