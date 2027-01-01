# Explanation quality diagnostics and exploratory uncertainty

Issue #34 adds separate diagnostics to the fixed-target study; it does not
replace the official recognition benchmark or create empirical results. The
frozen defaults are in [explanation-quality-config.json](explanation-quality-config.json).
Run the diagnostics only after the study sampling/window/checkpoint protocol
has been fixed. Validate on synthetic and development examples before held-out
execution. Do not select hyperparameters or baseline settings on held-out data.

## Independently audited control receipts

Every curve retains the actual ordered local-position permutation in its
local receipt. The frozen runner and sanitized-example report independently
validate the permutation against the saved attribution vector (descending
magnitude, ascending magnitude, descending signed score only where
applicable, and the same three seeded NumPy permutations). The derivation
audit does **not** call the explainer or checkpoint. It reconstructs every
Boolean kept mask as an integer bitset, checks equal probabilities for the
same mask wherever control curves overlap, and recomputes endpoint deltas,
AUCs, gaps, full top-k summaries, random-mean top-k and area values,
advantages and rank-informative flags. Across primary methods for one exact
target/window/checkpoint, shared masks must agree within the existing
fixed-target endpoint tolerance even when methods ran in separate resumed
processes. Synthetic positive and tampered/rehashed negative controls
exercise this contract; internally correct AUC arithmetic is not sufficient
to establish a common scorer.

This is a local receipt **consistency audit**, not independent model
execution/attestation or proof of the physical probability values. The
private receipts, attribution vectors and model/corpus artifact hashes
still require separately verified custody. No protocol hyperparameters or
recognition findings change. The scientific engine binds the new audit
source digest; if a formal study had been started under an older engine,
keep that study intact and use a new separately identified root for this
engine rather than silently rewriting old receipts or dropping the new
order requirement.

## Fixed-target perturbation controls

`explainers.quality_controls.perturbation_controls(words, attribution,
score_masks, signed=True/False)` uses the **same** classifier and fixed
original predicted label, window, tokenization and score callback for every
mask. The callback receives a Boolean `[number_of_masks, number_of_words]`
array, returns one finite probability per mask, and must preserve positions,
attention/padding and all non-word input fields. All original word positions,
including the target word, are in the primary budget. A word's subtokens are
masked/restored together. Recurrent models must use their same checkpoint and
correct probability (softmax or CRF marginal), not Viterbi IDs.

The primary order is descending absolute attribution. Least-important is
ascending magnitude. Both break ties by original index. Three random
permutations use fixed independent seeds; report each and their average.
A secondary descending **signed** order (positive to negative) is reported
only for signed methods; unsigned attention is not signed or label-specific.
All curves have n+1 points at equal masked-fraction budgets, including original
and all-baseline endpoints. The trapezoidal area divides by n. Lower deletion
AUC / higher insertion AUC favor early removal/restoration, conditional on
the fixed probability and artificial baseline. Scores may be nonmonotonic.
The gap is insertion minus deletion. At k=3,5,10, use effective k=min(k,n),
report original minus deletion score and insertion score minus baseline.
The method advantage over least/random is positive when the primary deletion
AUC is lower or insertion AUC is higher. Reject non-finite/out-of-range scores
or inconsistent endpoints. Constant magnitude and single-position rankings
are flagged not informative even though tie-index curves are retained for
transparent diagnostics; exclude these rank-based results from valid method
comparison and carry an undefined attempt. Constant **score** curves are
valid diagnostic evidence of insensitivity, not perfect explanations.

UNK replacement may create out-of-distribution contexts. Deletion or insertion
under UNK measures response to this perturbation, not causal relevance or
clinical validity. If the checkpoint supports a second position-preserving
baseline (e.g. a transformer MASK token), predeclare it on development data,
rerun the same explainer/seed with the alternate baseline, and preserve the
original score, target, model and word positions. `baseline_comparison`
checks endpoint consistency and summarizes contrasts in diagnostics. Report
alternate baseline results separately, or not applicable for unsupported
models. Never use padding if it changes effective sequence lengths or masks.

A parameter-randomization sanity diagnostic is optional and only valid when
one can instantiate a separate disposable model copy with compatible inputs,
label score and target, randomize its specified layers with a frozen seed,
and recompute the explanation *without* selecting a new target label. Compare
via `parameter_sanity`; record randomized layers, seed, original checkpoint
and procedure. Do not overwrite or corrupt trained checkpoints; no universal
pass threshold or randomized-model performance claim is implied. No such
empirical test is claimed by this implementation.

## Separate local diagnostics

- `positional_lime_diagnostics` keeps the original weighted-ridge estimator,
  random training-mask budget (256 plus `n+2` anchors) and returns signed
  coefficients, weighted training R²/RMSE and weighted held-out-mask
  R²/RMSE. The held-out masks come from independent deterministic RNG,
  exclude all fit masks and duplicates, and report actual counts. Short
  sequences can exhaust the finite mask space; held-out metrics remain
  undefined when no unseen masks, R² undefined for constant responses.
  The held-out mask neighborhood is not a held-out corpus or real-world
  text distribution. Training R² is descriptive, not out-of-sample fidelity.
- `ig_completeness` reports signed attribution sum, original-minus-baseline
  score delta, signed and absolute residual. Only valid when these endpoints
  are the actual IG path endpoints and attribution covers all varying input
  dimensions. A small residual is numerical path accounting, not an assurance
  of causal explanation quality.
- `attribution_agreement` reports top-k magnitude overlap/rank agreement and
  tie-aware Spearman; constant or one-position vectors have undefined ranking
  metrics. Sign agreement and signed rank agreement apply only if both
  explanations signed; zero is a distinct sign. Signed-rank agreement orders
  raw signed scores per existing convention, not magnitude. Method agreement
  is not faithfulness. `seed_stability` pairs independent explainer seeds
  41/42/43 on the exact same target; failed/missing repeats remain explicit.
  Collapse complete repeats at target level before statistical analysis.

## Reproducible target-weighted statistical summaries

Run `python code/report_explanation_quality.py --input results/quality.jsonl
--output results/quality-report.json` from the checkout root. Input is a long
JSONL metric table, generated by a frozen experiment driver. Every planned
eligible target/method/metric row must be present, including failed and
undefined rows; raw text and model weights do not belong in this input. Example
synthetic row (not a measured result):

```json
{"dataset":"ncbi","split":"dev","checkpoint_id":"synthetic-fixture","baseline":"UNK","bucket":"all","metric":"deletion_auc","method":"ig_magnitude","target_id":"doc1:span0","document_id":"doc1","target_label":"B-DISEASE","status":"scored","value":0.125}
```

Fields `dataset`, `split`, `checkpoint_id` (exact immutable run identifier),
`baseline`, `bucket`, `metric` define separate strata. Stable target IDs
include canonical window and position; `document_id` identifies the original
biomedical abstract rather than a sentence. `target_label` is the frozen
original checkpoint's label. Distinct perturbation control arms can be encoded
in `method` (e.g. `lime_magnitude`, `lime_random_mean`) for within-target
contrasts. Include explicit planned eligible target attempts even if every
method fails, use `status=failed` or `undefined` and JSON null, and maintain
separate selection/ineligibility denominators in the outer experiment report.
Duplicates or inconsistent document/label for the same fixed
(dataset, split, checkpoint, target ID) identity are rejected, even when
metric, bucket or perturbation baseline differs. Checkpoint, split and dataset
identities remain separate. Every non-scored row must have an explicit null
value, not an omitted field. The standalone JSONL report refuses duplicate
object member names and nonstandard nonfinite numeric constants, including in
the config, before summarizing or creating the report. These consistency checks
are not authentication of the underlying metric rows or cohort.
No pooled tokens, model seeds, method repeats or overlapping buckets as
independent observations. Collapse predeclared complete repeats per target
before creating metric rows; keep missing/failed repeat diagnostics and do not
silently average successful repeats only. Separate checkpoint strata are never
pooled by the CLI.

The estimand is the mean over scored eligible targets, not equal weight to
each document. Resample whole document blocks with replacement, recompute the
ratio of total scores to target count in each draw, and use percentile 95%
intervals from 2,000 draws (seed 20261228). Paired contrasts compute
method-A minus method-B within common scored **same-target** pairs first,
then resample paired document blocks jointly. Report eligible and scored
sample/document counts, failed, undefined and missing counts and common-pair
coverage. Not-common targets cannot be treated as zero; the complete-case
estimate may be biased by failures. Fewer than two scored documents yield
null interval; zero-width intervals are explicitly flagged degenerate, not
proof of certainty. All comparisons across metrics, methods, buckets and
seeds are exploratory and unadjusted; no significance or superiority claim
is justified by these intervals alone. Report the exact config and SHA256
fingerprints (source table/config); the script fails instead of overwriting
an existing output. Model agreement, numerical completeness and local
perturbation quality are distinct from clinical utility.
