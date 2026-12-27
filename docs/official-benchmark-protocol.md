# Official NCBI Disease benchmark preflight

This is the original **preparation protocol for issue #16**. Its frozen
input manifest intentionally records pre-execution status. The completed
execution is documented in the [verified benchmark report](benchmarks/ncbi-official-2026-12-27/README.md).
The currently supplied converted files lack an established conversion lineage;
this new path obtains the corpus directly from the publishers and does not
assume those existing files equal the official splits. NCBI describes its
[public-domain notice](https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/disclaimer.html)
and requests author citations. Cite Doğan, Leaman & Lu, *NCBI Disease Corpus:
A Resource for Disease Name Recognition and Concept Normalization* (2014).
Source: [NCBI Disease Corpus](https://www.ncbi.nlm.nih.gov/research/bionlp/Data/disease/).
Third-party model weights have separate terms; check before redistribution.

## Reproduction

Download the Complete Train, Development and Test archives from the official
notice page into a local directory with their original filenames. Do not copy
raw or derived corpus content into the repository or release artefacts.

```sh
python code/prepare_official_ncbi.py --archives /path/to/official-archives --out results/ncbi-official
python -m unittest discover -s tests -p test_official_ncbi.py -v
```

The converter validates archive and derived-file SHA-256, PubTator header,
annotation offsets, mention coverage and cross-split document disjointness.
It uses a fixed, text-only Unicode tokenizer (words or individual punctuation)
with one abstract per blank-delimited block and collapses the four annotation
categories to DISEASE. No gold annotation informs token boundaries. Two
train-only annotations ending inside words are projected onto the overlapping
whole token; the known quoted-vs-space discrepancy in one training annotation
uses the published offsets. Unknown mismatches are rejected. Dev and test
have exact token alignment. Identical repeated train PMID 8528200 is removed;
no dev/test records are dropped. See the [actual preflight manifest](ncbi-official-preflight.json)
for source and converted hashes and exception inventory. Pinning these bytes
prevents silent source changes; future revisions require a deliberate update.

| Split | Published blocks | Unique documents used | BIO tokens | Mentions used |
| --- | ---: | ---: | ---: | ---: |
| Train | 593 | 592 | 135701 | 5134 |
| Development | 100 | 100 | 23969 | 787 |
| Test | 100 | 100 | 24495 | 960 |

## Freeze and run, after correctness fixes merge

1. Freeze exact main commit, Python/dependency locks, archive/derived hashes,
   run configs, tokenizer, document segmentation, checkpoint model revisions
   and seeds 41, 42, 43. Ensure the loader preserves full original abstract
   token/label alignment and no entity is silently split at a punctuation
   boundary. Verify each model's coverage on synthetic data first.
2. Use the same frozen train/development data for the independent-word Naive
   Bayes baseline (deterministic), BiLSTM, BiLSTM-CRF and one biomedical
   transformer (BioBERT or PubMedBERT; record exact model revision and license).
   Use development-only selection with a documented stopping criterion.
   No test-derived thresholds, preprocessing choices or early stopping.
3. Evaluate each frozen run once on the final test split. Verify **24,495**
   original test tokens and **100** original abstracts are scored. Record
   strict IOB2 entity micro precision/recall/F1, counts, coverage, seed,
   wall time, hardware, software versions, exact commands and failures.
   Keep predictions local unless rights and privacy checks clear the artifact.
4. Report mean and population/sample standard deviation explicitly (choose
   one convention before running) for seeded models and single deterministic
   Naive Bayes metrics. A failed/missing seed is a failed/incomplete experiment,
   never silently omitted. Compare only scores with the same conversion and
   segmentation, not historical token accuracy or other published protocols.
5. Publish only verified aggregate results and a manifest of immutable
   inputs/configurations, following review of the corrected code. Full training
   and held-out evaluation remain **not run** in this PR.
