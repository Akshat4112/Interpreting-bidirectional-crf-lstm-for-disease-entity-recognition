# Frozen official NCBI execution — incomplete

This is a progress record for issue #16, **not a completed benchmark release**.
All previously identified engineering fixes have merged. The remaining work is
to finish the frozen seeded runs and validate every required result.

## Fixed inputs and protocol

- Training source: clean commit `26195038f9ceb982b2ecc46c7207c32322ed8043`.
- Dataset: the three official NCBI publisher archives, verified against the
  committed [preflight manifest](../../ncbi-official-preflight.json).
- Conversion: text-only Unicode tokens, abstract blocks, original train-only
  exception policy; 592 train / 100 dev / 100 test abstracts.
- Test coverage: 24,495 original tokens and 960 gold entity mentions.
- Seeds: 41, 42, 43 for each neural model; Naive Bayes is deterministic.
- Stopping/selection: fixed maximum epochs; choose minimum official development
  loss; no test-derived model, threshold, preprocessing or stopping choices.
- Recurrent settings: 20 epochs, batch 32, maximum chunk length 114, train-only
  vocabulary cap 5,000; all original abstracts reassembled before scoring.
- Biomedical transformer: PubMedBERT/BiomedBERT abstract+fulltext, pinned revision
  `e1354b7a3a09615f6aba48dfad4b7a613eef7062`; 4 epochs, batch 16,
  maximum window 192, learning rate 0.00003.
- Device: CPU; hardware/thread settings and complete installed dependency
  snapshots are recorded in the accompanying execution manifest and lock files.
- Statistics: population standard deviation (`ddof=0`), fixed before execution.
  Missing, failed or mismatched runs never become an average over fewer seeds.

`frozen-execution.json` is the actual pre-execution record. It contains original
local paths for auditability; adapt paths for another machine and freeze that
new execution record before training. `executor.py` is the exact hashed local
executor, archived as evidence rather than a second training implementation.
The pretrained snapshot's source identity, license metadata and local file
hashes are recorded separately. No pretrained weights are redistributed.

## Verified deterministic result

| Model | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent-word Naive Bayes | 0.611702 | 0.359375 | 0.452756 | 345 | 219 | 615 |

This evaluates all 100 test abstracts and 24,495 tokens. The reporter recomputes
strict IOB2 entity micro metrics from the saved label sequences and verifies
the stored metrics agree. This conversion is not automatically comparable to
published scores using a different tokenizer or annotation protocol.

## Execution status

See [results.json](results.json) for the latest verified per-run observations,
missing seeds, attempts and failure status. The document's `incomplete` status
is intentional. The deterministic baseline and BiLSTM seeds 41/42 have
verified (3 of 10 required runs); BiLSTM seed 43 and CRF seed 41 are running,
with the remaining CRF seeds queued. The JSON is a timestamped observation,
not a live status feed. The first transformer attempt was externally terminated with
exit code `-9` before its first training step. That attempt and its logs remain
local; a dependency-waiting local pipeline will retry the unchanged frozen
configuration once after the recurrent jobs finish, avoiding concurrent
neural training. No cause beyond the observed
termination is asserted, and no fabricated transformer score is supplied.

## Validation and reproduction

The frozen source passed all 42 distinct regression checks across the core,
TensorFlow and transformer environments. Optional-framework tests run in their
appropriate environment; they skip in the other environments. Six additional
reporter checks verify missing-seed handling, population deviation, strict
entity counts, duplicate/unknown seeds and changed metrics-file rejection, and wrong training-split fingerprints.

Obtain the authorized official inputs using the
[preparation protocol](../../official-benchmark-protocol.md). Recreate the
recorded Python 3.11 environments from the installed package lists, then use
the commands recorded in `frozen-execution.json` against the pinned source.
Checkpoints are selected using development loss and each saved checkpoint is
scored on test once. Completed jobs are verified and reused on restart; an
interrupted in-flight job must restart its unchanged configuration. This
executor does not claim per-epoch training recovery.

To regenerate a new, non-overwriting report from an execution directory:

```sh
python code/benchmark_report.py \
  --root /path/to/official-benchmark \
  --out /path/to/new-results.json
```

The reporter checks official source/derived hashes, frozen executor/dependency
hashes, source commit, seed, dev-selection policy, complete original-word
coverage, saved artifact hashes, pinned transformer revision and recomputed
entity metrics. It fails on inconsistencies. Gold labels, per-token predictions,
raw corpus files, execution logs and trained weights stay local; only verified
aggregate observations and provenance metadata belong in this PR.
