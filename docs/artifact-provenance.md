# Dataset and historical artifact provenance

The code license is MIT. This does not establish redistribution rights for
third-party datasets, pretrained weights or model-derived artifacts.
The original project credits Akshat Gupta and Silvia Cunico, supervised by
Prof. Roman Klinger at the University of Stuttgart.

## Dataset status

The README identifies the disease corpus as NCBI Disease. Exact upstream
revision, source download URL, annotation version, conversion procedure and
applicable redistribution terms were not recorded in the reviewed tree.
The gene corpus has no verified upstream identification in the reviewed docs.
Treat both as unverified provenance until their original sources and terms
are established. Do not equate the supplied converted splits with a verified
official release. No dataset is downloaded or relicensed by this cleanup.

The following inventory records Git blob IDs of the existing supplied files,
not upstream checksums. Runtime manifests should additionally record SHA-256
of the exact bytes used. Predicted files, CSVs and shared encoder pickles are
historical derived artifacts and should not be used as verified ground truth.

| Supplied path | Bytes | Git blob SHA-1 |
| --- | ---: | --- |
| `data/dfnew.csv` | 3568189 | `fd5ce448dd89588333d4cea116206353b77c609f` |
| `data/ner-disease/DatasetTrain.csv` | 3568189 | `fd5ce448dd89588333d4cea116206353b77c609f` |
| `data/ner-disease/dev-predicted.iob` | 215200 | `33e3114d216051defc467d9b1477e3b4da71f318` |
| `data/ner-disease/dev.iob` | 216168 | `56daa34b4beddfa69546553e42a57e4e11db75be` |
| `data/ner-disease/sentences.csv` | 1167606 | `d61df773fa254309dc56cc7f8e5937b63754b76c` |
| `data/ner-disease/test.iob` | 222273 | `196e29d4d6c1be0841ccbb0be4fab37b47e841d7` |
| `data/ner-disease/train.iob` | 1231878 | `11eee9374ecd229d9965b7cc5c9e705c510d2ee5` |
| `data/ner-gene/dev-predicted.iob` | 1500842 | `0af5f0cc6e9112c2dea88f9e1521017dff7228ac` |
| `data/ner-gene/dev.iob` | 1501442 | `8d1bc818f87043d7e7a52268b69c7edbd5317365` |
| `data/ner-gene/test.iob` | 1307871 | `fe5e89360e520693e0c7d3372a430b65b9331d81` |
| `data/ner-gene/train.iob` | 2397072 | `f812b44b45d50f47ba606c1cbe529a9afc90e7d2` |
| `data/tag2idx.pkl` | 56 | `9f100117696becebe5b168e2a68fcf1939ecc9c4` |
| `data/word2idx.pkl` | 67284 | `9d66c78a85d2f09f244dc833c77a6dd9f8b51602` |

## Removed generated files

This cleanup removes 129 generated/artifact entries from the current
tree, without rewriting history: caches, notebook checkpoints, W&B runtime
logs, historical model binaries and the unused keras-contrib gitlink.
Historic source and artifacts remain inspectable at
[reviewed commit d4e8dbd](https://github.com/Akshat4112/Interpreting-bidirectional-crf-lstm-for-disease-entity-recognition/tree/d4e8dbd8bfaef4126560d7b34058c3845245abd0).

Historical weights have no run-local encoder binding, verified metric record,
training-data fingerprint or reproducible training manifest. Their presence
must not be treated as evidence of the refactored model's performance.
Legacy scripts with hard-coded checkpoint names require migration before use;
the artifact/encoder work and LIME adapter work are tracked in issues #11/#12.

| Historical checkpoint | Bytes | Git blob SHA-1 |
| --- | ---: | --- |
| `models/ckpt1658656712.7332137.h5` | 7908768 | `ede44632b9aaa044f298bf2df6e5c007ee7eb72e` |
| `models/ckpt1658657038.4859684.h5` | 7908768 | `66337596ac7389c33aab5693c50e41e58db19930` |
| `models/ckpt1658657284.0920975.h5` | 7908768 | `459d3e4f24c8a68e4df4f9bc737a7bf49eb60a24` |
| `models/ckpt1658657642.6034737.h5` | 7908768 | `b3ae724a7393a6fc1a4f6cac11635a2c63deec30` |
| `models/ckpt1658660485.8331368.h5` | 7908768 | `3cadb2853d69d201efc1ae868f3fe682d0cb872c` |
| `models/ckpt1658924252.0276926.h5` | 7908560 | `1651af82a065c940d750f13f444841d85f40eb8c` |
| `models/ckpt1659004205.661997.h5` | 7908560 | `3757b4d938ff0c529f35f5c18e17600a591739dd` |
| `models/ckpt1659004542.551056.h5` | 7908560 | `5facf6599ad9cd50faf7eb9f9901287021ac7417` |
| `models/ckpt1659180753.284699.h5` | 7908560 | `b33047129a908d59b8891bfc9a19a75572094866` |

## Storage policy

Keep executable source, small synthetic test fixtures, experiment configurations
and verified metric/provenance summaries in Git. Ignore local environments,
cache files, runtime logs, generated results and trained weights. Store large
validated models in a release or an explicitly selected artifact store only
after their provenance and redistribution terms have been established. Include
an encoder, configuration, seed, package lock, data SHA-256, code commit and
evaluation protocol for every released checkpoint. No release uploads or
Git history rewrites are performed by this change.
