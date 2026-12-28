# Recurrent same-checkpoint explanation adapter

The adapter reuses the saved recurrent checkpoint, encoder vocabulary and BIO
labels from the recognition benchmark. Dependencies: the differentiable CRF
marginal implementation (#31) and quality-control diagnostics (#34). This is
not a reproduction of historical GALE and does not claim real-corpus results.

## Fixed target and score

For an original abstract position `j`, use `floor(j / max_len) * max_len` as
the start of the exact nonoverlapping training/inference chunk, retaining the
same encoded IDs and right padding. The target label is the original softmax
argmax (BiLSTM) or Viterbi decoded tag (BiLSTM-CRF). Explanation scores target
this immutable label even if the perturbed prediction changes. CRF scores are
true marginal probabilities from the learned transition matrix and unary
potentials, not per-token softmaxes or decoded tag IDs. They are probabilities
under the actual checkpoint's unconstrained linear-chain CRF, not a new
BIO-constrained decoder. Literal `PAD` in the input is encoded as `UNK`, just
as the trained encoder does.

The differentiable embedding tail reuses the checkpoint's dropout (in inference
mode), bidirectional LSTM, and output layers. Before scoring, it verifies the
original and baseline unary outputs against the original model graph. The
adapter explicitly carries the real input mask through the LSTM and CRF, so
interpolation never promotes padding or changes length.

- LIME-style: independently replace word positions with `UNK` and fit the
  shared signed weighted ridge surrogate against the fixed-label probability.
  Report fit and disjoint-mask fidelity where defined; small neighborhoods can
  have no unseen binary mask.
- IG: integrate gradients of the same probability along the straight path from
  the `UNK` embedding at valid positions to the original embedding, using
  Gauss-Legendre quadrature (25 steps by default). Sum embedding contributions
  with signs preserved. Report the signed completeness residual against the
  actual endpoint scores. Padding cannot contribute. An already-UNK position
  has no change along this path; the local surrogate may still give nonzero
  estimated coefficients due to its finite, regularized neighborhood.
- Attention is not applicable to these architectures and raises explicitly.

Attributions cover only the real positions in the training chunk. A position
outside that chunk is outside the receptive input, not a zero-valued attribution.
Repeated tokens retain separate positions. Attributions in the adapter are not
normalized to sum to one. The driver reports a failed method if it encounters
invalid shape/value, missing gradient, unsupported architecture, mismatched
original target label, or unverified bundle.

## Usage

Load an authorized trusted local bundle and the exact preprocessed splits:

```sh
python code/run_recurrent_explanation.py \
  --checkpoint /path/to/verified/bilstm-run \
  --dataset ncbi --data-root /path/to/official \
  --document-idx 0 --word-idx 1 --out /path/to/new-dev-smoke.json
```

This explicit-target **development-only** smoke command checks all three split
fingerprints against the training manifest and loads the stored model and
encoder. It produces a new local JSON receipt with checkpoint hashes, target
and window coordinates, aligned signed attributions, and diagnostics or an
explicit failed method error. It returns nonzero on any failed method, refuses
to overwrite receipts, and does not export raw words. The example indices are
illustrative smoke coordinates, not the frozen selected study sample. No
held-out explanation command is provided by this utility.

The frozen study runner should source selected positions and expected labels
from #30, independently replay persisted held-out recognition predictions
using `validate_persisted_test_predictions`, and keep aggregate metrics apart
from local per-target artifacts. A reusable `RecurrentScorer` can be passed to
successive `RecurrentWindow` objects for the same model/encoder; this reuses
compiled inference and gradient functions while preserving distinct targets.

## Validation and limitation

`tests/test_recurrent_explanations.py` includes an analytic single-token
recurrent probability/IG case, tiny trained model bundle roundtrips for both
families, repeated positions across document chunk boundaries, parity with
original predictions, strict provenance checks, and fail-closed development
receipts. Full frozen trained-bundle development smoke and held-out
explanation experiments require the verified original bundles and exact
corpus, and are separate evidence gates. Do not mark the scientific study
complete based on synthetic tests alone.
