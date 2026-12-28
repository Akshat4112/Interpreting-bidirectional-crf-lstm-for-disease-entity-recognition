# Differentiable BiLSTM-CRF target scores

The recurrent explanation target is the tag assigned to a fixed valid token
by the original checkpoint's **Viterbi** decoder. Use the same learned linear
emissions and transition matrix, and do not replace the target tag when
masking other inputs. For a sequence of length \(L\), its path score is

\[
s(y,x)=\sum_{t=0}^{L-1} e_t(y_t)+\sum_{t=1}^{L-1} A_{y_{t-1},y_t}.
\]

Here \(A_{ij}\) is the trainable transition from `i` to `j`. Boundary scores
are fixed zero, as in the actual training loss and decoder. There is no
additional BIO legality mask in this checkpoint architecture; imposing one
only in the explainer would explain a different model. Label strings and
indices come from the verified run's encoder, not hardcoded class indices.

For target token \(t\) and original decoded tag \(k\), differentiate the
marginal

\[
p_t(k)=\frac{\sum_{y:y_t=k}\exp s(y,x)}{\sum_y \exp s(y,x)}.
\]

`CRF.token_marginals(emissions, mask)` computes this quantity for all tokens
and tags by forward-backward in log space and normalizes each message to
avoid accumulating large common offsets. Summing normalized forward and
backward messages and applying a tag-axis softmax cancels these offsets.
Right-padded, contiguous boolean masks describe each row's actual sequence
length. Padded positions have zero outputs and do not enter valid marginals.
The output uses float32, except for explicit float64 emissions. It is not a
new decoder, does not alter model training or serialization, and does not
use integer Viterbi IDs as probabilities. The Viterbi tag need not have the
largest individual marginal because Viterbi chooses the most probable path.

Example with an **already verified**, locally available recurrent bundle:

```python
import tensorflow as tf
from run_artifacts import load_recurrent_bundle

model, encoder, manifest = load_recurrent_bundle("/path/to/run", expected_dataset="ncbi")
assert manifest["model_kind"] == "bilstm_crf"
crf = model.get_layer("crf")
emission_model = tf.keras.Model(model.input, crf.input)
# ids: actual encoder-transformed chunk, right-padded with reserved PAD ID 0.
mask = tf.not_equal(ids, encoder.word2idx["PAD"])
decoded = model(ids, training=False)
emissions = emission_model(ids, training=False)
probabilities = crf.token_marginals(emissions, mask)
# Freeze token and corresponding decoded tag before perturbations.
score = probabilities[row_index, token_index, decoded[row_index, token_index]]
```

This is a fixed **token** score; it is not the probability of an entire
entity span, and multiplying token marginals cannot produce a CRF span
probability. A constrained path-partition score would be necessary for a
separate span-target protocol. The new tests compare the marginals with
exhaustively enumerated small CRFs and finite differences, assert
padding and Viterbi invariance, and train/save/reload a synthetic model to
check unchanged reproducibility and finite embedding gradients. These are
engineering checks, not measurements of explainability on the official
NCBI corpus. Verify the actual model bundle before a real-corpus run.
