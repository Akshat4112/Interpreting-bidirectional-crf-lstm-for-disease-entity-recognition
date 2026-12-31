# Official NCBI frozen explanation execution

This entry point orchestrates the preregistered study (#37); it does not train a
model, download data, repair missing checkpoints, or assert scientific results
from successful synthetic tests. The experiment is **not complete** until all
nine model/seed identities, formal development runs and held-out attempts are
verified. See [protocol v1](ncbi-explainability-protocol-v1.md) and
[checkpoint recovery](explanation-checkpoint-recovery.md).

Before resuming or finalizing a run, the current engine checks the saved
control permutations and all derived metrics as well as consistent scores
for any identical kept mask across methods (see [control receipts](explanation-quality.md)).
Earlier engineering smokes remain separate evidence. A study root made under
another engine digest stays immutable; use a new root rather than patching
old control receipts.

## Engineering smoke versus formal study

A development-only smoke of an individual available checkpoint can use
`run_recurrent_explanation.py`, `verify_crf_marginals.py`, or the transformer
smoke utility as appropriate. These are engineering checks, **not** the formal
pilot. When all nine original or separately verified frozen-protocol recreated
checkpoints exist, register the complete cohort before the formal development
phase. Never mix original and recreated identities as if they were the same
trained run: each registration and output retains origin and exact hashes.

## Run with local authorized inputs

Use the original official archives, verified normalized corpus, and trusted
checkpoints. Run one model/seed per invocation in its appropriate TensorFlow
or transformer environment. Do not copy model weights, raw corpus, decoded
prediction sequences or target-level receipts into Git. The command accepts no
unfrozen training, reduction of target count, or alternative explanation
configuration. All scientific source and configuration digests are recorded.

```sh
export DATA=/local/official-ncbi
export ARCHIVES=/local/official-archives
export STUDY=/local/results/ncbi-explainability-v1
# TF_PY or HF_PY: explicit Python executable for the current model.
# For a reproduced run, pass its verified local recovery receipt as below.
"$TF_PY" code/run_frozen_explanation_study.py register \
  --data-root "$DATA" --archives "$ARCHIVES" --out-dir "$STUDY" \
  --checkpoint /local/bundles/bilstm-seed41-... \
  --reproduction-receipt /local/receipts/bilstm-seed41.json
# Repeat register for every model and seed (omit reproduction-receipt for exact originals).
"$TF_PY" code/run_frozen_explanation_study.py freeze-dev \
  --data-root "$DATA" --archives "$ARCHIVES" --out-dir "$STUDY"
# Formal pilot, one checkpoint per invocation; dev is default.
"$TF_PY" code/run_frozen_explanation_study.py run \
  --data-root "$DATA" --archives "$ARCHIVES" --out-dir "$STUDY" \
  --checkpoint /local/bundles/bilstm-seed41-... \
  --reproduction-receipt /local/receipts/bilstm-seed41.json
# Repeat formal dev for all nine, each in its correct runtime.
"$TF_PY" code/run_frozen_explanation_study.py status \
  --data-root "$DATA" --archives "$ARCHIVES" --out-dir "$STUDY"
# Once every formal dev attempt is scored, the frozen study can advance.
"$TF_PY" code/run_frozen_explanation_study.py freeze-test \
  --data-root "$DATA" --archives "$ARCHIVES" --out-dir "$STUDY"
"$TF_PY" code/run_frozen_explanation_study.py run --split test \
  --data-root "$DATA" --archives "$ARCHIVES" --out-dir "$STUDY" \
  --checkpoint /local/bundles/bilstm-seed41-... \
  --reproduction-receipt /local/receipts/bilstm-seed41.json
# Repeat test for every preregistered model/seed and verify the covered cohort.
```

`freeze-dev` refuses an incomplete/changed nine-checkpoint cohort. Formal dev
uses fresh canonical document predictions and the predeclared target rule;
all eligible positions and bucket counts are recorded with no additional
selection by score. `freeze-test` independently validates all development
plans/attempts and verifies receipt coverage before deriving any held-out
sample from the already-saved recognition predictions. Held-out model
inference independently reproduces all recognition tags exactly and rebuilds
the target plan; any disagreement aborts. The same configuration, artifact
hashes, runtime versions and all-nine development gate are required on every
held-out invocation. Existing recognition result hashes remain unchanged.

## Local record layout and recovery

- Root `study-config.json`, `frozen-dev-cohort.json`, `frozen-test-plan.json`
  bind corpus, code, protocol, model registry and complete formal-dev receipts.
- Per model/seed `registration.json`, `explanation-runtime.json` record local
  paths, exact original/recreated manifest identity, receipt hashes and runtime.
- Per phase `canonical-predictions.json` and `plan.json` record exact local
  canonical tags and frozen selected target identities, all eligible counts,
  primary bucket memberships, and expected method attempts.
- `attempts/<identity>.json` is an atomic, exclusive, digest-checked record
  per target/method/seed, with position mapping, fixed target tag and scores,
  signed coefficients or unsigned attention, method diagnostics and elapsed
  execution time. All three LIME seeds are stored for stability; only the
  preregistered LIME seed 42 receives the same-budget faithfulness controls as
  IG and transformer attention. IG and attention have one deterministic slot
  labeled seed 42 for record identity; do not treat them as seed repeats.
- Once every expected attempt is present, `attempts.jsonl`, `pairwise.jsonl`
  and `completion.json` are materialized and immutable. A phase with any
  failed attempt is not complete. `pairwise.jsonl` compares primary methods
  within the same target and LIME repeats separately. Degenerate rankings and
  unavailable held-out-surrogate fidelity are recorded as undefined by the
  diagnostic routines; neither implies method failure or convincing evidence.
- `setup-failures/` records unavailable, mismatched and framework-failing
  inputs explicitly; such a failure is not an empty or successful phase.

A process interruption leaves every already-published record intact. Running
the same invocation again independently reconstructs the plan and verifies
existing attempt hashes/alignment, then executes only missing atoms. No
concurrent worker can own the same checkpoint lock. A deliberately failed
method is *not* an interrupted/missing method; it retains a failed receipt and
blocks a successful phase gate. If a genuine transient fault needs a rerun,
keep this failed evidence and start a different documented output directory
with the same frozen inputs and protocol; do not delete, overwrite or silently
exclude any failed target. A code/configuration/runtime change is likewise a
new run and requires a newly verified formal dev phase before held-out use.

Per-target arrays and local paths are not publication artifacts. Only
sanitized aggregate reports, independently verified coverage, and expressly
authorized examples/figures may be distributed. A low IG residual or faithful
masking curve does not establish clinical validity, correct disease decisions,
or recovery of the original GALE method.
