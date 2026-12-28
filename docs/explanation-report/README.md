# Interpreting disease NER decisions: research report scaffold

**Status: draft research report; held-out explanation results pending.**

Original research project: **Akshat Gupta and Silvia Cunico**, supervised by
**Prof. Roman Klinger, University of Stuttgart**. This report is the new
reproducibility and explanation-study follow-up, not a reconstruction of an
unavailable paper. The historical method is referenced as GALE in the
original project documentation; its original specification must be recovered
before claiming reproduction or comparative results.

## Abstract (planned study, not measured outcomes)

The central question is whether position-aware explanations faithfully
characterize the decisions of disease named entity recognition models,
especially BiLSTM-CRF, under controlled perturbations. The completed official
NCBI recognition benchmark establishes a frozen comparison corpus and trained
model protocol. The new study evaluates local surrogate explanations and
integrated gradients of fixed original model decisions, with transformer
attention as an unsigned diagnostic, under matched controls, coverage checks
and document-clustered uncertainty. **This scaffold does not contain
held-out explanation measurements, and no explanation method has yet been
shown superior by this report.**

## 1. Research scope and prior recognition result

The [official NCBI recognition report](../benchmarks/ncbi-official-2026-12-27/README.md)
is a separate completed benchmark, including its validated 10-run strict IOB2
entity-level precision/recall/F1 and corpus/model provenance. Its numbers
are recognition accuracy, not explanation faithfulness. This follow-up does
not change those results or use the historical token-level accuracy as an
entity-level recognition score.

The primary question is not whether this study can build another recognizer,
but which source words support or oppose an actual sequence-labeling decision,
and whether estimated feature importance predicts score changes under the
fixed perturbation protocol. Prediction correctness and explanation quality
are reported separately; either can be poor even when the other appears good.

## 2. Methods (preregistered design)

The full v1 protocol is maintained in issue [#30](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/issues/30).
Use the committed version and digest for the real study. Required final report
contents:

| Method/model | Fixed scalar and diagnostic scope |
| --- | --- |
| BiLSTM | Original argmax BIO class softmax probability at the chosen original word |
| BiLSTM-CRF | Genuine CRF marginal for the original Viterbi BIO tag at the chosen word; not a softmax of unaries or a decoded tag ID treated as a probability |
| BiomedBERT | Original argmax BIO class softmax probability at the actual first scored subtoken in the original benchmark window |
| LIME-style attribution | Position-indexed binary input masking, weighted ridge, signed coefficients, fixed seed/budget and unseen-mask fit diagnostics |
| Integrated gradients | Fixed target score and matched UNK reference embedding path, signed aggregation over each visible position, completeness residual |
| Attention | Transformer only, unsigned, non-label-specific final layer head-mean diagnostic; not proof of causal attribution |

Every source word's actual visible positions and the target's original
abstract/word identity must remain fixed through perturbations. Report the
exact checkpoint's context window and how out-of-window words and partial
subtoken fragments are handled. Boundary-error cases explain a fixed tag, not
a whole disease-span probability. Preserve the true masking policy and
position mapping. Do not equate signed and unsigned attributions.

Use the existing official development split for a separately identified pilot.
The frozen held-out sample comprises deterministic, capped categories of
exactly recognized mentions, missed gold mentions, spurious predicted
mentions, boundary mismatches and same-document gold/prediction O controls.
Record candidate, selected, unique-target, valid, failed and undefined counts
per model, trained seed and category; avoid counting overlapping categories as
independent targets. Samples enriched for error types are not prevalence
estimates. Any change after pilot must be committed as an explicit versioned
amendment before held-out explanations are opened; never choose targets or
thresholds using held-out explanation results.

## 3. Checkpoint and corpus provenance

The recognition report pins official publisher archives, BIO conversion and
normalized split digests, source/training commit, checkpoint manifest and
artifact hashes, software snapshots, seed and hyperparameter settings.
The separate explanation execution must identify the **actual** checkpoint
cohort, not assume the previous trained artifacts are still locally available.

- **Original**: exact manifest/artifact hashes match a recorded recognition
  bundle, plus the same evaluated label/word alignment.
- **Frozen-protocol recreation**: source data, clean source revision,
  hyperparameters, selection and pretrained provenance match the frozen
  training plan; new manifest/artifact hashes and recomputed recognition
  metrics are recorded separately. It is not the previous trained checkpoint
  merely because it has the same architecture and seed. Never copy old
  recognition metrics onto a new checkpoint. A trusted local execution
  provenance receipt must accompany each recreation.
- **Unavailable or unverifiable**: do not substitute another model, a
  randomly initialized model or a historical untrusted serialized checkpoint.
  Record missing model/seed and mark the applicable cohort incomplete.

The final report will give a per-run aggregate inventory and a sanitized
reproduction receipt; raw corpus, model weights, raw predictions, private
paths, training state and real per-target explanation data remain local.

## 4. Development pilot versus frozen held-out experiment

| Study stage | Current report content |
| --- | --- |
| Synthetic/offline checks | Functional test infrastructure exists; exact integrated test and CI receipts required |
| Official dev explanation pilot | Pending evidence: all predeclared methods, target scope, fixed-score parity, coverage, failure checks, controls and observed runtime |
| Official held-out explanations | **Pending; no measurements in this report** |
| GALE | Original specification and independently verified implementation/reproduction pending |
| Independent corpus | Deferred extension; dataset licensing, separate model training/selection and evaluation protocol needed |

A development-only smoke result is not the final pilot, and neither is a
held-out explanation result. A test failure or missing target is not a zero
attribution or a substitute target. Do not normalize the reported numerical
results by silently removing failures or missing model seeds. If a method is
unsupported for a model, mark it not applicable rather than fabricate an
attribution. Record every source of failure and every mathematically undefined
metric; distinguish these categories from valid finite zeros.

## 5. Explanation results (to be populated only from verified outputs)

The final report must present the following quantitative analyses, with units,
actual denominator and source artifact hashes. Until issue #37 provides
verified held-out outputs, these are table specifications rather than reported
results. This scaffold deliberately contains no empty score cells that could be
mistaken for measured zeros.

1. **Study coverage**: model, trained seed, verified checkpoint identity,
   bucket, selected targets, unique documents, method, eligible, attempted,
   scored, failed, undefined metrics, reasons and whole-inventory digest.
2. **Faithfulness**: deletion AUC (lower), insertion AUC (higher), their gap,
   fixed original/baseline endpoint score, matched random and least-important
   controls, and paired common-target intervals for contrasts. Explain score
   normalization and signed/magnitude ranking conventions.
3. **Stability and agreement**: repeated LIME-seed agreement and LIME/IG
   pairwise signed/magnitude agreement, transformer attention magnitude-only
   comparisons, actual supported top-k, missing counts and degenerate cases.
4. **Method diagnostics**: LIME held-out mask surrogate fidelity and fitting
   budget, IG completeness residual and integration budget, unsigned
   attention limitations, baseline sensitivity if part of the frozen plan.
5. **Uncertainty**: document-clustered paired bootstrap for the same model
   checkpoint, target/context and methods. Explicitly identify model-seed
   variability versus document sampling variability; no pseudoreplication.
6. **Error analysis**: compare predeclared correct/missed/boundary/spurious/
   matched-negative categories using the sampled denominators, and show
   representative cases selected by an explicit reproducible rule. Examples
   illustrate behavior and limitations, not population-level evidence.

The plotting/analysis code belongs to #38. Its planned per-model, trained
seed and split outputs are `report.json` (coverage and aggregate diagnostics),
`metric-summary.csv`, and where permitted anonymized `example-*.svg` heatmaps
and perturbation curves. Keep source target plans and raw attempt rows local;
verify sanitized outputs and link their actual files after execution. Actual aggregate plots
must link to the exact sanitized data used to produce them. A conceptual
architecture figure may be shown before experiments; numeric charts, example
attributions and effect sizes may not be populated from synthetic demo data
without explicitly labeling them synthetic.

## 6. Limitations and deferred work

UNK deletion/insertion is a controlled perturbation diagnostic which may make
inputs unlike those seen during training. It is not clinical validation,
causal feature attribution, or proof of a model's internal reasoning. The
CRF and softmax outputs differ mathematically; cross-model comparisons of
model-specific predicted-class scores are descriptive. An enriched target
sample is conditional on the trained model and bucket definitions, not an
unweighted estimate of corpus-wide explanation quality.

GALE (#35/#36) is a separate historical-method recovery/reproduction task.
Until the authoritative original specification is available and implemented
and tested, the report must state that this work is pending and refrain from
inventing an acronym expansion, algorithm, result, or paper citation.
An independent authorized corpus (#39) is a separate extension. The initial
NCBI-only result is not independent-domain generalization or a state-of-the-art
claim. It must not be described as peer-reviewed, clinically validated or as
establishing method superiority without appropriate evidence.

## 7. Reproduction and publication acceptance

The [acceptance checklist](acceptance-checklist.md) specifies the verification
receipts, final result artifacts and publication constraints. Keep this report
in **draft** until every required NCBI-only gate has passed. Any final paper
submission, public release tag or external publication requires the authors'
appropriate review/approval; this scaffold does not create one.
