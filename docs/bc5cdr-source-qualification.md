# BC5CDR independent-corpus qualification (issue #39)

Status: **source and leakage preflight completed; training/explainability experiments not yet run.** This is an independent biomedical disease corpus, not evidence of a causal general-domain effect. The core NCBI explanation study takes priority.

## Authoritative sources and rights

- [NIH/NLM corpus catalogue](https://www.ncbi.nlm.nih.gov/research/bionlp/Data/) links the [official release](https://ftp.ncbi.nlm.nih.gov/pub/lu/BC5CDR/).
- The release's [README](https://ftp.ncbi.nlm.nih.gov/pub/lu/BC5CDR/README.txt) identifies the released database as a US government work and permits use and reproduction, with author citation requested. Cite Wei et al., *Overview of the BioCreative V Chemical Disease Relation (CDR) Task* (2015), and Li et al., *BioCreative V CDR task corpus: a resource for chemical disease relation extraction* (2016), [DOI 10.1093/database/baw068](https://doi.org/10.1093/database/baw068). Third-party publication text and model weights may be subject to separate rights; this study will keep raw and converted corpus, checkpoints, and per-token text out of Git.
- Use only the annotated original split files, not DNorm/tmChem predicted annotations or reformatted mirrors. The published task has 500 abstracts in each split. Disease annotations have mention spans and MeSH concept identifiers; the study uses only Disease span labels for BIO, ignoring Chemical/CID rows (except structural validation). This is a disease recognition extension with a different annotation protocol/population, not an arbitrary pooling of domains.

## Verified byte identity and preflight, 2026-12-28

All three PubTator files downloaded from the official release. README SHA-256: `926992c39d681becfdf9ba907de8d9e5096d1b44eabc014d22ba8f8d387a491f`.

| Split file | SHA-256 | Unique abstracts | Disease mentions | Chemical mentions | CID relations |
|---|---|---:|---:|---:|---:|
| CDR_TrainingSet.PubTator.txt | `7afcec134e3d4871e74b0398d92850d3c9ac94c0bdc780003f2d60184c012bd8` | 500 | 4182 | 5203 | 1038 |
| CDR_DevelopmentSet.PubTator.txt | `9e18d8e700168887a7919e62f67ac2ce2357e3f409a48ee992906abdd80fe3e5` | 500 | 4244 | 5347 | 1012 |
| CDR_TestSet.PubTator.txt | `a3c48d5f35bdfce20c2371778abedc9fd24d1da092207072e5181ad53c8d0e2f` | 500 | 4424 | 5385 | 1066 |

Checks: PubTator title/abstract PMIDs match; annotation PMIDs match document; disease span surface equals title + space + abstract slice; disease spans are nonoverlapping and aligned exactly to the existing text-only Unicode tokenizer (word or individual non-whitespace punctuation); six/seven-field mentions and four-field CID records are present. All 12,850 disease mentions passed exact offset/boundary checks. No duplicate PMID or normalized title+abstract in any split. Zero overlap between all three split pairs and between each BC5CDR split and **all** NCBI official splits (verified against the pinned archive hashes and 592/100/100 unique NCBI documents). Normalization for exact-content overlap test: Unicode NFKC, casefold, whitespace collapse, SHA-256. These checks do not prove absence of semantic near-duplicates or model pretraining contamination.

## Execution gate and predefined plan

1. Build a deterministic converter using the same text-only tokenization, one original abstract per block, independent of labels. Validate counts, offsets, coverage and exact split fingerprints. Record raw and derived hashes; abort on changes. Retain all documents, including those without disease mentions. Keep output local.
2. Finish NCBI study (#30, #34, #37). Freeze BC5CDR-specific hyperparameters, model revision, each seed and dev-only selection before evaluation. Train separate dataset-specific BiLSTM, BiLSTM-CRF and BiomedBERT checkpoints. Do not initialize with NCBI fine-tuned weights unless a separately preregistered transfer experiment.
3. Reuse the frozen applicable fixed-target protocol with BC5CDR-specific manifest and sampling. Score CRF marginals and softmax labels at the original model prediction, same input window, same perturbation budgets and random controls; attention unsigned only.
4. Report within-model paired method metrics, document-clustered uncertainty, failures and exact coverage separately by corpus. Use matched comparisons only where targets/metrics are compatible; no causal cross-domain inference. Cross-corpus results are not directly comparable classification scores because annotation/selection differs.
5. Produce aggregate evidence and reproducibility instructions, not raw text, weights or predictions. No actual model training or explanation measurement in this qualification note.

Issue #39 remains open until the converter, checkpoint runs and actual independent-corpus explanation measurements are completed.
