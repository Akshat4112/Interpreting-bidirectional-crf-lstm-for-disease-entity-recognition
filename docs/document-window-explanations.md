# Explanations in the exact benchmark window

The official NCBI transformer uses document blocks with non-overlapping
192-token overflow windows. Its prediction for a word is the class at the
first subtoken (`offset[0] == 0`) in exactly one window. An explanation must
use that same window, including padding/special tokens, not a separately
re-tokenized sentence. The adapter reuses `train_biobert.encode_split` and
`predict_to_word_tags` (both are part of the frozen recognition protocol).

## Adapter contract

Use `load_transformer_bundle` for a trusted local artifact and load the
**complete** normalized split using `load_iob(..., segment="document")`.
`DocumentWindowIndex(model, tokenizer, split_dataset, manifest, split="dev")`
requires the corresponding split fingerprint and exact manifest segmentation,
window policy, label map and max length. Its `predictions()` reconstructs all
original tags; pass the tag at the frozen target position into
`target(document_idx, word_idx, expected_label=...)` to check singleton
inference parity. The target label and subtoken position never change under
perturbation, even if a different label becomes most probable. It is also
possible to pass `split="test"` only under the frozen research protocol; there
is no test-data smoke path.

The returned context follows the existing score/explanation API:

```python
from explainers.document_window import DocumentWindowIndex

index = DocumentWindowIndex(model, tokenizer, dev, manifest, split="dev")
predictions = index.predictions()
context = index.target(document_idx, word_idx,
                       expected_label=predictions[document_idx][word_idx])
local_scores = context.explain("lime", seed=42, n_samples=256)
positions = context.document_word_indices
assert len(local_scores) == len(positions)
```

Mask columns and explanation values correspond to *visible word positions*,
not every word in the original document. `context.alignment()` reports the
listed document positions, excluded positions, partial words and exact target
window/subtoken. If a word straddles a boundary, only the visible subtokens
are masked and aggregated. This includes continuation-only source tokens if
they appear in the target window; the target itself is always at its scored
first subtoken. Repeated spellings remain distinct positions. Out-of-window
words have no attribution (not zero attribution), and cross-window
comparisons must retain context length/coverage. Insertion and deletion leave
all special tokens, padding, position/type/attention inputs fixed. Integrated
gradients and LIME stay signed; attention averages final-layer heads from the
fixed target subtoken, sums over visible pieces and is unsigned, not
label-specific, and not causal evidence.

## Dev smoke (not research evidence)

The technical smoke requires the original verified local NCBI transformer
bundle (seed 41, 42 or 43) and official development BIO file. It checks hashes
against the published recognition report, including the original manifest
hash, refuses to substitute a newly trained/synthetic model, and loads no
held-out corpus. Output is a new local JSON positional coverage receipt.
No document content, model weights, or experiment metric is published.
A setup or method failure returns exit code 2 with explicit coverage/error.

```sh
python code/smoke_document_window.py \
  --checkpoint /path/to/transformer-seed41-run \
  --dev /path/to/official-ncbi/dev.iob \
  --out /path/to/local/document-window-dev-smoke.json
```

The smoke selects first gold entity starts in two eligible development
documents. This is a technical check only; the bucketed deterministic sample
for the actual study is separately frozen under #30. No full-dataset
explanation metrics are claimed. Tests include a tiny offline verified model,
overflow and split-word fixtures, repeated words, edge padding, reconstruction
parity, fixed-class masks, all three explainers, invalid coverage, manifest
mismatch and a rejection of the synthetic artifact by the production gate.
The original frozen real-corpus development smoke remains pending until the
original run bundle and official development file are recovered.

### Development tokenizer-only preflight (28 Dec 2026)

Reconstructed the official dev split from the pinned archives and verified
its normalized fingerprint against the frozen recognition results. Verified the
source model revision's original `config.json`, `vocab.txt` and
`tokenizer_config.json` SHA-256 values against `pretrained-files.json`.
The original `encode_split` reproduced the published development preflight:
**100 documents, 23,969 word starts, 184 windows, 23,969 supervised tokens**.
The independent position-map check found 23,969 unique scored starts and
10 continuation subtokens in later windows. This confirms why boundary-aware
handling matters on actual development inputs. This run used only the verified
source tokenizer (not the original selected checkpoint tokenizer/model) and
must not be treated as a trained-model explanation smoke or a research result.
