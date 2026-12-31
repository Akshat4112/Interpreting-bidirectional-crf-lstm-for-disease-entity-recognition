# Error analysis and sanitized figures (issue #38)

This reporting **tooling** is independent of model execution. Genuine results
remain blocked by #37; no actual NER explanations or completed error analysis
are claimed. Complete the frozen development pilot, independent checkpoint
and corpus verification, and held-out work before producing a research report.

## Run once per checkpoint and split

```sh
python code/report_explanation_examples.py \
  --plan results/local-target-plan.json \
  --attempts results/local-attempts.jsonl \
  --completion results/completion.json \
  --out results/local-error-report \
  --source-kind 'LOCAL EXPERIMENT (provenance review required)'
```

Synthetic tests use `--source-kind 'SYNTHETIC FIXTURE'` instead. Both labels
are embedded in every figure. Actual mode requires the frozen driver completion receipt and independently
rechecks canonical plan ID, per-record digests, engine/model bindings,
raw attempt file digest and all coverage counts. A completed receipt with
recorded failures produces a non-passing report; absent inventory is rejected.
The report also uses the independent [control-receipt audit](explanation-quality.md):
rebuild frozen ranking permutations and mask identities, recompute every
curve summary and compare shared mask probabilities across methods for the
same exact target. These integrity checks do not independently verify model or corpus provenance. No raw target rows, registered model weights or source text
are included in generated outputs. Inspect results before sharing; output is
local, not automatically committed. The source plan and attempts are not safe
to publish. The output directory must be new.

Use the #30 per-model/seed/split protocol plan. *Exactly* the `selected_for`
bucket memberships determine the capped, overlapping strata; other candidate
memberships are not used. All selected targets count in the `all` union once.
Error types: exact match (strict correct span), missed mention (no overlap),
false positive (no gold overlap), boundary error (positive overlap but not an
exact span), and matched negative (same selected document, both labels O).
NO pooling across model seeds or checkpoints. These are separately sampled
within-model error groups, not equal-sized or representative clinical cohorts.
Report empty candidate groups and candidate/selected counts. The current v1
plan does not specify frozen entity-length, OOV or context strata; do not
invent/post-hoc stratify these in confirmatory results. Extend and freeze a
separate development-only protocol if scientifically warranted.

Each JSONL attempt must supply `target_id, target_label, model_kind, model_seed,
checkpoint_id` (manifest SHA256), `split, method, seed, status`. The exact
inventory includes LIME explainer seeds 41–43, deterministic IG (`seed=42`),
plus deterministic attention (`seed=42`) for transformers only. Preserve
failed or undefined attempts (null attributions/controls) rather than omit
rows. For scored rows, provide `word_positions` (original document word
indices in exact visible order), `target_local_idx`, `attributions` in that
order, `diagnostics` from the explanation adapter, and `controls` from
`explainers.quality_controls.perturbation_controls` at minimum for primary
LIME42/IG/attention. No duplicate attempts or wrong targets, mismatched labels,
models, seeds, split, checkpoint, windows, probability endpoints, invalid
sign policy or missing inventory admitted. Curve AUCs and random control
advantages are independently recomputed. Missing diagnostics remain undefined.
A report containing recorded failed/undefined method attempts exits nonzero.
No attempts are synthesized to meet coverage.

## Output

- `report.json`: SHA256 input links, explicit source label, checkpoint,
  selected/candidate counts, status counts per method/explainer seed, metric
  summaries with document-block clustered intervals, same-target paired
  exploratory contrasts, and example selection inventory.
- `metric-summary.csv`: sanitized aggregate metric summary only (no target or
  document identifiers). The same-target comparisons use the existing #34
  implementation; all intervals unadjusted and exploratory. Primary LIME seed
  42, IG and attention compared within a checkpoint. Other LIME runs assess
  stability, not extra independent observations. Ranking with
  constant-magnitude vectors is undefined; score insensitivity is recorded
  separately. Target absolute attribution mass fraction describes the target
  token versus all other visible positions, not necessarily the complete
  mention or clinical semantic evidence. Method agreement does not imply
  faithfulness. No recognition F1 is reported here.
- `example-*.svg`: ordinal word labels `W1...Wn`, black outline at the fixed
  target position, signed red/blue scales shared across signed methods within
  each example, separate unsigned purple attention scale. Matching deletion
  and insertion plots show primary magnitude, least-important and mean random
  curves for each scored method. Raw words deliberately absent; the chart is
  alignment-aware but is not a clinical or linguistic interpretation.

Each error bucket selects one lowest and one highest **IG gap advantage over
random** from valid ranked examples; ties resolved lexicographically by local
frozen target ID. If exactly one valid example, it is included once. If no
valid IG example, omit that bucket's figure; never substitute a handpicked
one. Every figure lists the rule and report lists candidate count. This gives
counterexamples as well as strongest examples without modifying the frozen
sample or claiming the selected examples represent the population. Never tune
on these examples. For context/surface hypotheses, inspect authorized source
text only locally and annotate after scoring; do not publish text or
unsupported clinical/causal conclusions. Empty/failed groups must remain visible.
