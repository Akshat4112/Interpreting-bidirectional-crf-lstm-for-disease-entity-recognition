# Preregistered official NCBI explanation study (v1)

**Protocol ready; real explanation experiments not yet executed.** This is a new
study of disease-tagging explanations, not another recognition benchmark and not
an assertion that the historical GALE method has been recovered. The
[completed recognition report](benchmarks/ncbi-official-2026-12-27/README.md)
remains unchanged. The machine-readable counterpart is
[`ncbi-explainability-protocol-v1.json`](ncbi-explainability-protocol-v1.json).
Commit and digest the final study code and this configuration before any
held-out explanation is inspected. Issue #37 is the separate execution gate.

## Question and fixed target

How faithfully do LIME-style attribution and integrated gradients explain the
*actual* disease-label decision made by the BiLSTM-CRF, and how do these
methods behave on the BiLSTM and a biomedical transformer under the same
within-model perturbation and evaluation protocol? The official recognition
models supply the cases, not clinical evidence or a ground truth for
attributions. Both recognition and explanation behavior can be wrong.

- Use all three recognition-model seeds **41, 42, 43** (nine model runs).
  Naive Bayes is excluded from gradient and attention comparisons; it is a
  recognition baseline, not a recurrent/transformer explanation method.
- Primary target identity: `(split, zero-based abstract/document index,
  zero-based original word index)` in the frozen, normalized official corpus.
  The class is that model's **original predicted BIO label** at the position,
  even for classification errors. Do not select the gold label instead,
  re-argmax after masking, or change the index. Check that the unmasked
  explanation context reproduces the original decoder label at that word.
- Model-specific scalar: BiLSTM softmax probability at the original position;
  BiLSTM-CRF **forward-backward marginal probability of the original Viterbi
  tag**, not Viterbi IDs, logits, the argmax-marginal tag, or a softmax of
  emissions; BiomedBERT softmax probability at the first scored subtoken.
  Use the exact original finite-length non-overlapping chunks/windows,
  tokenizer, padding and attention mask from the evaluated checkpoint.
- A boundary-error case still explains one tag's probability, not the entire
  span. No span-level probability or causal entity explanation is claimed in
  this primary study. A future constrained-CRF span probability would require
  its own definition and validation before a separate comparison.
- Mask the visible source word's input ID(s) to model UNK, preserving context
  length and all position mappings; IG interpolates corresponding UNK
  embeddings. Unmasked and all-masked scores must match endpoints. Do not
  concatenate alternative windows, shift indices, silently truncate targets,
  or treat words outside the scored window as zero attributions. Record
  document-to-window mapping and exclusions. Attention is unsigned,
  non-label-specific final layer head mean from target subtoken, summed over
  visible source word subtokens. It is not a causal explanation.

## Deterministic target selection

Use the official 100 dev abstracts for a **development-only pilot** and the
100 disjoint official test abstracts for the final analysis; never resample or
retune the fixed study on test. Prior recognition scoring is acknowledged; the
explanation metrics and their held-out outputs have not yet been observed.
Obtain fresh dev predictions from the corresponding verified checkpoint and
its original inference route; for test use that exact checkpoint's stored
aligned prediction rows, verified against the unmasked inference context.
Do not use the historical repository data (`data/ner-disease`) instead of
publisher-derived verified official data. Do not publish raw prediction rows,
raw texts, per-target selections, or weights in Git.

For each `(model kind, trained seed, split)`, identify unique positional
candidates using strict IOB2 disease spans (`B-DISEASE` plus immediately
following `I-DISEASE` tags). Ignore orphan predicted I tags *for span scoring*
(as in strict IOB2), but keep original labels for the fixed-class score and
report their count; invalid gold labels are an error.

| Bucket | Candidate anchor |
| --- | --- |
| Exact match | Start of each identical gold/predicted span |
| Missed mention | Gold span start with no overlap with a predicted strict span |
| Boundary error | Start of each unmatched gold or predicted span with positive overlap with the other span set |
| False positive | Predicted span start with no overlap with a gold span |
| Matched negative | Both gold and predicted `O` word in a document selected above |

Independently rank unique candidates within the first four buckets by
ascending SHA-256 hexadecimal digest of ASCII
`20261228|split|bucket|document_idx|word_idx`. Break ties by numeric document
and word position. Rank is independent of model kind and seed, giving common
candidates common rank in each split; candidate sets differ with model errors.
Cap each bucket at **2 dev / 10 test positions** without replacement. Negatives
use the same hash ranking within documents selected in the other buckets,
first selecting at most one per document, then remaining ranked positions up
to the same cap; never substitute unrelated documents or oversample. Report
eligible and selected counts, empty buckets and orphan prediction counts.
Repeated tokens, multiple mentions and distinct starts are retained via
positions, not word strings. Deduplicate selected positions across buckets;
record all memberships (`buckets`) and the capped categories that actually
selected the target (`selected_for`). Summarize each category using
`selected_for`; descriptive multi-bucket memberships must not inflate counts.
The unique union is the unit of overall summary, not a pool of duplicated
category rows. Missing/empty buckets are reported, not filled with other
cases. This deliberately enriched sample is **not prevalence-weighted** and
cannot estimate the overall disease frequency or corpus-wide explanation
quality without additional weighting and a separate validated design.

The pure selection helper in [`code/explanation_protocol.py`](../code/explanation_protocol.py)
accepts aligned lists of original gold and predicted document labels:

```python
from explanation_protocol import select_targets
plan = select_targets("dev", gold_labels, checkpoint_predictions,
                      model_kind="bilstm_crf", model_seed=41)
for target in plan["targets"]:
    # Use document_idx/word_idx and fixed target_label with the exact-window
    # adapter; document_idx is the original official corpus block index.
    print(target["target_id"], target["selected_for"])
```

This text-free selection helper enforces alignment and split/seed scope, but
is not a substitute for source/bundle and actual score-context verification.
The returned plan may reveal disease locations and must remain local.

## Methods, controls and analysis

| Setting | Frozen value |
| --- | --- |
| LIME-style weighted ridge | 256 seeded random position masks **plus** all-present, all-absent, one-omission-per-visible-word anchors; exponential width 0.25, ridge alpha 0.001 |
| LIME repetition | Seeds 41, 42, 43; seed 42 primary; stability across all three; up to 128 distinct unseen fidelity masks per fit (actual count/undefined cases reported) |
| Integrated gradients | 25 integration steps; preserved fixed mask/context and UNK embeddings; signed aggregation; completeness residual |
| Attention | Transformer only, final-layer mean attention, unsigned |
| Rankings | Absolute attribution magnitude; ties by original position; signed measures compare signed methods only |
| Perturbation controls | Least-important (ascending magnitude) and three random rankings (seeds 41, 42, 43); identical full deletion/insertion curves (all n+1 points). Optional signed descending secondary only for signed explainers; no target-locked comparison in v1. |
| Top-k | 3, 5, 10; actual clipping to visible context size reported |
| Primary faithfulness | Deletion/insertion trapezoid AUC of original target probability, gap = insertion minus deletion; lower deletion and higher insertion generally preferable; same input/baseline endpoints |
| Paired uncertainty | 2,000 document-clustered bootstrap replicates, seed 20261228; same model seed/target IDs, paired methods/controls, exploratory 95% percentile intervals |

Document clusters account for dependence among multiple targets within an
abstract; do not treat them as IID. Report per-model/seed summaries with paired
common-target denominators, actual document counts, finite/undefined counts
and perturbation validity. Aggregate neural seed results only if all three
seeds complete, and do not claim independent samples by pooling all seeds.
Compare methods only within the same trained checkpoint and target/context.
Between-model scores are descriptive because predicted labels, target sets,
context sizes and score distributions differ. Signed and unsigned methods
must not be treated as sign-comparable. AUC is a masking diagnostic, not
clinical accuracy or proof of causality. Preserve coverage and failure
reasons; no dropped target or synthetic zero for a failed explanation.

## Artifact verification and reproducible execution gate

The completed recognition report supplies exact manifest SHA-256 and every
model artifact SHA-256 for all nine checkpoints. The JSON protocol also pins
original archive bytes, BIO bytes, normalized fingerprints, PMID digests and
counts. Original checkpoint directories were not present in the fresh
workspace on 28 December; independently retrieved official publisher
archives and derived BIO files passed all pinned SHA-256/normalized count
checks. The local verifier reported **0/9 exact original model bundles** and
**verified official corpus**; no inference or explanation was run by this
preflight. The data and checkpoints are intentionally not committed.

```sh
python code/explanation_protocol.py \
    --bundle-root /path/to/local/artifacts/bundles \
    --archives /path/to/local/archives --data-root /path/to/local/official \
    --out /path/to/local/explanation-original-inventory.json
python -m unittest discover -s tests -p test_explanation_protocol.py -v
```

The inventory exits nonzero if any original bundle or corpus split is missing,
ambiguous, altered or unverifiable. `verify_original_bundle()` compares all
bundle artifact hashes and manifest bytes to the committed recognition report,
not merely self-consistent hashes; no model is loaded. Hash verification is
integrity evidence, not an endorsement of arbitrary third-party serialized
files. Use only locally produced or otherwise trusted model bundles.

If an original bundle is unavailable, reconstruct the complete run from the
frozen clean training commit, official data and pinned pretrained source,
training/seed/window protocol and runtime-only memory amendment, as documented
in the recognition report. Record a separate verified reproduction receipt
with new run ID, manifest bytes/hash, artifact hashes, dependency/runtime
provenance, dev checkpoint selection, alignment and metric recomputation.
Use `verify_retrained_bundle(run_dir, receipt_path, datasets=verified_datasets)`
with the official datasets returned by `verify_corpus()`. The local receipt
must explicitly record `run_kind: retrained_frozen_protocol`, `run_id`,
`model_kind`, `seed`, `frozen_plan_sha256`, `source_commit`,
`manifest_sha256`, `artifact_sha256`, `original_manifest_sha256`,
`manifest_equals_original`, `normalized_split_sha256` for all three splits,
`metrics` (precision/recall/F1), and, for transformer recreation,
`pretrained_source_sha256` (the pinned verified converted safetensors digest).
The verifier checks artifacts, recognition source/selection/hyperparameters,
reported software versions (platform may differ), official split fingerprints,
and recomputed held-out recognition metrics. Record the receipt digest with
the cohort and explainability run. A receipt must arise from a trusted local
execution; a digest alone cannot establish that a rerun actually trained from
the stated inputs.
Never pass a recreated bundle as byte-identical to the original, mix results
or silently overwrite the original aggregate report. Select and freeze the
cohort before explanation experimentation. If any recreation fails its
protocol/coverage verification, mark the study incomplete. Only then derive
dev/test predictions using the verified new cohort and evaluate the
corresponding explanations explicitly as reproduced models.

**Gate order:**

1. Verify complete trusted nine-bundle cohort and official source/normalized
   splits. Freeze target algorithm, model identity, method/control settings,
   exact evaluation code/environment and protocol digest.
2. Validate synthetic adapter/metrics tests, then run all planned dev targets
   using original benchmark windows and check score alignment, zero
   setup/method failure rate, finite probabilities/attributions, expected
   endpoints, coverage, stability/undefined reporting and runtime.
3. A dev-only amendment, if necessary, must be explicitly versioned and
   recorded before creating held-out targets or inspecting test explanations.
   Re-run the dev pilot under the amended protocol. Do not adjust recognition
   checkpoints, bucket rules, explanation parameters or target sample in
   response to held-out explanations.
4. Generate the held-out target inventory deterministically with the final
   frozen cohort and protocol. Persist exact target IDs, bucket counts,
   document/word mappings and input/manifest/protocol digests locally; score
   all predeclared seeds, methods and selected positions. Resume only from
   matching complete target rows; record every failure and never substitute
   a different sample. Publish only validated aggregate metrics and coverage.
5. Any setup or method failure, missing seed, changed context, nonfinite
   score or missing attempt makes the primary run incomplete. Degenerate
   mathematically undefined metrics are explicitly counted and omitted only
   from that metric's finite mean, not from coverage. Missing source
   specifications for GALE and independent-domain data are separate tasks.

## Resource budget

At most 10 dev or 50 test targets per model/seed (all five buckets), hence up
to **90 dev / 450 test** unique targets across the nine checkpoints, before
any positional deduplication or naturally absent buckets. The original
recurrent windows include at most 114 words, transformer windows at most
192 subtokens including special tokens. Each target has three LIME fits,
one IG path, transformer attention once, and full n+1 deletion/insertion
curves plus controls. Batch only equivalent perturbations within memory
limits; changes to numerical/scoring budgets require a recorded dev-only
amendment. Dev pilot latency and peak memory should estimate actual held-out
cost before executing; checkpoint at completed target-level rows so resource
interruptions do not silently change the sample. Record wall time, hardware,
software versions and all attempted/scored/failed counts. If resources are
insufficient, stop and mark the run incomplete rather than dropping hard
cases or shortening windows in the held-out study.
