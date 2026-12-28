# Development-only BiLSTM-CRF engineering receipt

**Status: two technical checks passed on one recreated checkpoint. This is not a formal development cohort, a held-out explanation experiment, or a scientific result.**

On 28 December 2026, the engineering checks loaded a newly trained BiLSTM-CRF
seed 41 bundle produced under the frozen official NCBI recognition protocol.
The frozen reproduction receipt was independently validated against the
publisher archives, normalized corpus, training commit, hyperparameters,
local artifact hashes and saved recognition outputs. The recreated manifest
is not byte-identical to the historical manifest. This is a separate model
identity and does not replace the completed historical recognition benchmark.

## Identity and integrity

| Item | SHA256/value |
| --- | --- |
| Origin | `retrained_frozen_protocol` |
| Model/seed | `bilstm_crf` / `41` |
| Frozen recognition training commit | `26195038f9ceb982b2ecc46c7207c32322ed8043` |
| Frozen recognition plan SHA256 | `b701c45db20a851063aca22f999acbd88f9052d8a0031097e1b52d60eb393db6` |
| Recreated bundle manifest SHA256 | `b44220022e9dbb06d0e5b56247cc373020d74c96acfd3522dd97241e13d2e019` |
| Historical bundle manifest SHA256 | `3c229cd437d0ec1d22d587db5812b5db8a101085e553e19b775dd5959d4d96b2` |
| Recreated checkpoint SHA256 | `8a448930df27514461c588a515634fb3c5b16fc34038722241f1955fa2735f9b` |
| Recreated encoder SHA256 | `5ac9f826653df3d2303a44a968fa5a44e627d2a690ae798c00fcc37f71e27b5e` |
| Official normalized dev split SHA256 | `a01d40e4fadb026275ba3d26bbeb56f25954c0b010c851bca01fa99050841c91` |
| Engineering code tree / pre-receipt PR head | `858fad12f83cdbaf3959d6ba3cd5c285fbe7e5c6` / `a28f5cadd2725b61327d225198721e0cb594be3b` |
| Local recreation receipt SHA256 | `5ed22f5bef1740a61b098ecaa563c1db2c99baa7e6a6feb58bfdb5bcfee020ef` |
| Local marginal engineering receipt SHA256 | `bbdfe1b581659ce0a892c41bc36bc7b935aaf0ff18dc5cb0c6c93dc64b5def01` |
| Local recurrent explanation smoke receipt SHA256 | `f5b24ac1ac15e6cfa1fa4cb0f9e57ff961888db62cdb36a6f31ad86c59e0f6bb` |

The hashes were independently compared with the local manifest, checkpoint,
encoder and three source receipts. Raw receipts, per-position values, model
weights, text, target/document identities and local paths are retained only
in the authorized local execution workspace.

## Technical checks performed (not sampled research measurements)

| Engineering check | Result |
| --- | --- |
| Official dev split coverage | 100 documents; 23969 tokens |
| Original Viterbi decoding unchanged | Pass |
| Finite marginal / finite embedding gradient | Pass / pass |
| Maximum partition-gradient / marginal numerical delta | 1.2338161e-05 |
| LIME-style fixed decoded-label marginal smoke | Pass; 114 finite aligned signed values; 256 random masks plus anchors (372 total), 128 distinct unseen fidelity masks |
| Integrated gradients engineering smoke | Pass; 114 finite aligned signed values; 25 quadrature steps |
| IG probability-path completeness residual (absolute numerical diagnostic, one target) | 0.00025535344 |
| Held-out explanation inference | Not run |

The marginal/gradient smoke and the LIME/IG smoke were independent technical
checks on fixed development positions. The latter used the first available
gold mention start as a deterministic engineering-only target; the actual
explained scalar was the unchanged original Viterbi tag's token marginal.
No formal target sampling or method ranking was performed. The finite aligned
values and numeric residuals demonstrate the code path executed; they are
not evidence of average faithfulness, superiority, statistical significance,
clinical validity, or GALE reproduction. All nine artifact registrations,
formal development cohort completion, held-out replay and full preregistered
experiment/report remain required by the frozen study.
