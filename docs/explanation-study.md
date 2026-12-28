# Same-checkpoint explanation experiments

This experimental driver requires the verified, dataset-specific trained
transformer bundles provided by the run artifact work (#11). Do not use
untrusted historical serialized files. The method comparison is deliberately
limited to a single transformer per dataset, not BiLSTM versus BioBERT.

Run from the `code/` directory, with authorized local data and separately
trained local bundles in the documented transformer environment:

```sh
python run_disagreement_study.py --datasets ncbi conll2003 \
    --checkpoint ncbi=../models/ncbi-run \
    --checkpoint conll2003=../models/conll-run \
    --methods lime ig attention --n-sentences 100 --seed 42 \
    --out-dir ../results/fixed-target-study
```

The study samples original test sentence indices without replacement, then
selects the first gold entity-start word of each eligible sentence. The
label being explained is the model's original argmax at its first subtoken,
whether or not correct. That position and label remain fixed throughout
every perturbation. All methods use the same local checkpoint and tokenization. The normalized test
split fingerprint must match the model run manifest; use identical BIO files
and preprocessing (including IOB2 normalization).
The study fails visibly on lost words, overlength sentences, unsupported
attention, or invalid results; it never creates zeros to mask errors.

* Local surrogate: LIME-style position binary masks, exponential kernel
  on the masked fraction (width 0.25), weighted ridge alpha 0.001, signed
  coefficients for the fixed-class probability. Includes unmasked, fully
  masked, and single-omission anchors plus seeded random masks.
* IG: Captum layer integrated gradients of the same target probability
  against UNK input embeddings, additive signed aggregation over embedding
  dimensions and subtokens.
* Attention: final-layer head mean, from the target subtoken to source word
  subtokens (sum). Unsigned and not label-specific; do not infer causality or
  compare sign agreement with attention.

Unsigned ranking measures use attribution magnitude; sign and signed-rank
metrics use original signed values and only compare signed methods. Stable ties and degenerate cases follow the
existing saliency metric conventions. Deletion/insertion mask all subtokens
of a word with the tokenizer's UNK ID; no sequence shifts, attention-mask
changes or re-tokenization. Curves use the target-class probability and
trapezoidal area. This is a perturbation faithfulness diagnostic, not clinical
validation. Different tokenizations and task label spaces across domains
still preclude a causal claim about comparative agreement.

Outputs: `sampled_sentences.csv`, `coverage.csv`, `disagreement_long.csv`,
`disagreement_summary.csv`, `faithfulness_long.csv`, `faithfulness_summary.csv`,
and `config.json` with run manifests and protocol. Summaries retain dataset,
checkpoint, bucket, method(s), metric/k and attempted/scored/failed counts.
No reference CoNLL training vocabulary means no OOV buckets. Buckets can
overlap; do not interpret counts as independent samples. Default failure-rate
threshold is zero; setup failure or no valid pair always produces nonzero exit.
Significance/bootstrap comparisons are deliberately deferred to a separate
independent-domain sampling and statistical protocol.

The legacy `interpretability_compare.py` entry point now delegates to the
same validated driver. Historical cross-model NB/BiLSTM/transformer comparison
is not reported as explanation-method agreement. The optional recurrent
softmax adapter accepts canonical and legacy BIO labels and reports signed
position-aware local surrogate coefficients; it rejects decoded CRF IDs
rather than inventing probabilities. CRF marginals are not yet implemented.

No full-corpus explanation measurements are claimed in this change.

For the separate official-NCBI explainability research follow-up, see the
[preregistered v1 protocol](ncbi-explainability-protocol-v1.md). It uses the
frozen recognition corpus and exact document contexts, multiple case buckets,
all nine trained neural model seeds, and dev-only quality gates. The original
sentence-based experimental driver above remains a distinct exploratory tool;
it does not implement that full protocol or constitute real study results.
