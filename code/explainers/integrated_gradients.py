"""Fixed-target signed probability Integrated Gradients."""
from explainers.same_model import TransformerSentence, FixedTarget


def integrated_gradients_word_attribution(model, tokenizer, words, target_word_idx,
                                          *, target_label_id=None, n_steps=25,
                                          max_length=192, device=None):
    if device is not None:
        model.to(device)
    sentence = TransformerSentence(model, tokenizer, words, target_word_idx,
                                   max_length=max_length)
    if target_label_id is not None:
        if not 0 <= target_label_id < model.config.num_labels:
            raise ValueError("target label is outside model label set")
        sentence.target = FixedTarget(target_word_idx, target_label_id,
                                      str(model.config.id2label.get(target_label_id, target_label_id)))
    return sentence.explain("ig", n_steps=n_steps)
