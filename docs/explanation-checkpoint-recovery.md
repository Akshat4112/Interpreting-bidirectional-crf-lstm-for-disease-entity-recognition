# Explanation checkpoint recovery (#37 readiness)

The completed recognition benchmark and its [frozen evidence](benchmarks/ncbi-official-2026-12-27/README.md)
are the source of truth for the December 27, 2026 run identities. Recognition
metrics alone cannot reconstruct the inference weights. Original run manifests
and prediction/checkpoint bytes are not retained in Git or GitHub Actions
artifacts. A fresh workspace search found no original run bundles; this does
not preclude owner-held copies elsewhere. If found, compare the exact manifest
SHA and every artifact hash with `results.json` and use the exact verified original.

A different checkpoint is **not** the original even if seed, P/R/F1 and chosen
training epoch match. If originals remain unavailable, re-run the frozen
training protocol without outcome-dependent selection. These are new runs, with
separate exact model identities, environment records and recognition results.
Never modify the original benchmark report, or substitute new artifact hashes
into it. Compare the newly trained models as a separate cohort and disclose
that the explanation study does not explain the exact original bytes.

## Recreate once, validate, and retain outside Git

Use the report's complete commands and dependency snapshots in a fresh private
workspace and its pinned clean source checkout `26195038f9ceb982b2ecc46c7207c32322ed8043`.
Publisher archive digests, converted BIO/PMID hashes, normalized split hashes,
seed schedule and source-model bytes are fixed. The official archive retrieval
was repeated successfully on December 28: all three SHA-256 values matched the
frozen plan and the converter reproduced 592/100/100 abstract blocks,
135,701/23,969/24,495 tokens and 5,134/787/960 mentions. No raw text is copied into
this repository.

The original observed execution times were ~11.2 minutes BiLSTM, ~11.5 minutes
BiLSTM-CRF and ~109 minutes transformer, summed across each family's three runs.
With recurrent families parallel and then transformers sequential, this is about
121 minutes of the original CPU workload, excluding setup, checks and explanation
experiments. Runtime can differ with hardware and limits. Use a sufficiently
large disk for temporary transformer Trainer outputs and do not assume RAM
capacity from the number of logical CPUs. Reproduce the original non-reentrant
activation-checkpoint runtime amendment; do not lower epochs, batch size or
change windowing to silently fit resources.

One run at a time avoids losing the whole matrix on interruption. Complete and
locally verify each bundle before proceeding. Partial run directories are failed
or interrupted attempts, not completed receipts: retain them separately and
start a new uniquely named run rather than overwriting or merging incompatible
artifacts. Do not mix original and retrained runs into one unnoticed cohort.
The included preflight tool validates candidate manifests against the frozen
report and records pass/fail identification; it does not launch training or
model inference. For retrained runs it independently checks recognition metrics
from the saved exact full test prediction sequence, using the original scoring
function. This is a fixed recognition reproduction check, not an explainability
experiment or test-set-based selection.

```sh
# In research checkout with pinned core dependencies, after training or recovery:
python code/checkpoint_recovery.py --official /private/official \
    --bundle /private/recovery/artifacts/bundles/bilstm-seed41-... \
    --out /private/recovery/receipts/bilstm-seed41.json
```

The tool fails closed on source commit, config, split, package versions,
manifest binding, metrics or coverage mismatches. Merely verifying a retrained
bundle does not prove execution used the pinned original pretrained model
bytes or runtime amendment: retain the original checked pretrained-source
receipt, full training command, runtime environment snapshot, and log digest
outside Git. A new cohort needs explicit study registration and freeze before
held-out explanation work; its exact new manifest hashes must be registered.
Existing explanation adapters that accept only original report hashes should
continue to enforce that identity unless a separately reviewed protocol adds
explicit retrained-cohort support.

For actual dev explanation pilots, first complete #30, #31–34 as applicable,
verify target identity and fixed prediction score alignment against the new
selected checkpoint, and record all pilot failures and timings before freezing
any test schedule. GALE (#35–36) remains independently gated. The real
explanation matrix/results (#37), error analysis (#38) and final report (#40)
remain explicitly not run by this recovery preparation.

## Restart the isolated retraining matrix

`run_frozen_retraining.py` validates the exact clean training source, original
lock digests, frozen corpus, dependency snapshots, and (for transformers)
source/conversion digests before each invocation. Use the same private root as
the reproduction instructions, with `repo/`, `pretrained/`, `pretrained-safe/`
and the local converted official corpus. Run the wrapper from the updated
research checkout using a Python environment that includes the pinned core
`seqeval` dependency. The model workers use their separate verified interpreters.

```sh
python code/run_frozen_retraining.py --root /private/recovery \
   --official /private/official --tf-python /private/tf-venv/bin/python \
   --hf-python /private/hf-venv/bin/python --models bilstm_crf --seeds 41
# The preceding invocation is preflight only. To actually repeat frozen
# training and score recognition once after development-only selection:
python code/run_frozen_retraining.py --root /private/recovery \
   --official /private/official --tf-python /private/tf-venv/bin/python \
   --hf-python /private/hf-venv/bin/python --models bilstm_crf --seeds 41 --execute
```

A cohort lock prohibits simultaneous execution by this wrapper in one private
root. One run at a time writes its start record, training log, end record and a
verified per-run receipt; the same invocation safely revalidates and skips an
already completed unique bundle. Multiple complete candidates cause a hard
failure (rather than choosing based on test metrics); an incomplete directory
is retained as a failed/interrupted attempt. Once the dev pilot succeeds, omit
`--models` and `--seeds` to request all nine frozen neural runs. Never execute
another process writing to these same bundle roots concurrently. Preserve the
private root on durable storage. Local process interruption is not guaranteed
resumable within a Trainer run; completed runs are the restart boundary.
