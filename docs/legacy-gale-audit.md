# GALE source recovery and historical method audit (#35)

**Status: original manuscript not recovered; faithful GALE reproduction remains
blocked.** This does not block the independently specified LIME/IG explanation
study. The original paper is needed to establish method identity and claims.

## Evidence available

The repository's historical 2022 code and project notes establish the following
limited facts. They do not establish an acronym expansion or formal algorithm.

| Evidence (pinned revision) | Directly supported | Missing or ambiguous |
| --- | --- | --- |
| [2022 README](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/blob/bdee4dba8f9452708097b44d036c18adf3a77c1d/README.md) | Names LIME and GALE for interpreting BiLSTM-CRF predictions, documents a local LIME execution path | No GALE equations, reduction function, results or citation to original manuscript |
| [Research notes](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/blob/7192813/docs/Approach.txt) | Research question compares sequence modelling with a count-based baseline | No GALE specification; referenced presentation not identified |
| [July 2022 local explainer](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/blob/4629939c2e4ce6b7220539f112b147ea6d1561d0/code/Explainer.py#L32-L102) | Fixed word index 2, position-dependent ELI5 explainer, UNK replacement, maximum replacement 0.7, seed 42; collects positive features per tag only | No specific global method; retained list loses sign, magnitude and position; sample preview of four does not establish actual fitting sample size; model/encoder pairing not verified |
| [July 2022 corpus loop](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/blob/4629939c2e4ce6b7220539f112b147ea6d1561d0/code/Explainer.py#L104-L138) | Iterates reconstructed legacy training sentences and writes per-sentence dictionaries to `words_dicts.csv` | No reducer or normalization, no independent split or coverage accounting; sentence boundary construction can omit final tokens and final sentence; not a validated global explanation result |
| [August 2022 embedding visualization](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/blob/6042916793a79c60c79e0aee51ecaf79db7726e6/code/BioBertEmbeddings.py) | Plot title refers to LIME and GALE; script selects token rows by tags then applies t-SNE to embeddings | Plotting embeddings by label is not an implemented GALE reduction or proof of attribution faithfulness |
| [June 2026 later report generator](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/blob/fe161cf5ef01f707bae465c128fda2c3db987826/docs/generate_report.py#L698-L709) | A later generated technical report describes GALE as corpus-level aggregation of local LIME explanations | Secondary retrospective summary, not the original paper; no equation, aggregation procedure, evaluation or source supporting the statement |

## Search boundary

The accessible Git refs contain 50 pre-2024 commits. Historical source and
notes (including the alternate historical branch) were inspected. The one
report PDF in the accessible tracked history was added in June 2026 alongside
its report generator; it is not the 2022 manuscript. Targeted searches of
connected documents did not establish an original paper. This is not a claim
that the manuscript does not exist on another machine or account. The owner
has indicated the original paper is currently unavailable and will look for it.
Do not treat legacy binaries or generated CSVs as verified artifacts; neither
is required to recover the textual method specification.

## Reproduction gate for #36

Once the authors' original manuscript/version is available and authorized for
use, record its SHA-256, title/version/date, attribution and section/equation
references in a local evidence manifest. Resolve all of the following before a
claim of faithful reproduction:

1. Formal definition, input/output, explanation target and original score:
   token/label versus span, fixed predicted tag or gold label, marginal or
   Viterbi decision; signed feature weights or feature-presence lists.
2. Local explainer fit settings, sampling/masking distribution, replacement
   semantics, kernel, regularizer and position dependence.
3. Global aggregation function (including handling of repeated words,
   normalization by token frequency, class denominators, signs, positional or
   context grouping, coverage and uncertainty).
4. Exact corpus/split, checkpoint selection, vocabulary and model identity;
   establish whether historical training-data aggregation is intended and how
   it can be compared on the new frozen official corpus.
5. Claim-by-claim mapping to source code, actual results and metrics; label
   each deviation. Only then specify the matched local/global baseline and
   tests. New proposed reductions must have a different name until identity
   is demonstrated.

No new GALE equations, experimental values or novelty claim are inferred here.
