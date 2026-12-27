from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from data_loader import NERDataset
try:
    import tensorflow as tf
except ImportError:
    tf = None
try:
    import torch
    from transformers import BertTokenizerFast
except ImportError:
    torch = None


@unittest.skipIf(tf is None, 'TensorFlow environment is not installed')
class RecurrentCoverageTests(unittest.TestCase):
    def test_roundtrip_boundaries_with_entity_across_chunks(self):
        from Train import Encoder
        for length in (113,114,115,229):
            words = [f'w{i}' for i in range(length)]
            tags = ['O']*length
            tags[112:115] = ['B-DISEASE'] + ['I-DISEASE']*min(2,length-113)
            ds = NERDataset([words],[tags],'synthetic')
            enc = Encoder(vocab_size=300).fit(ds)
            x,y = enc.transform(ds)
            self.assertEqual(len(x),(length+113)//114)
            self.assertEqual(enc.decode_predictions(ds,y),[tags])
            real = np.concatenate([row[row!=0] for row in x])
            self.assertEqual(real.tolist(),[enc.word2idx[w] for w in words])

    def test_unknown_gold_labels_fail_loudly(self):
        from Train import Encoder
        enc = Encoder().fit(NERDataset([['a']],[['O']],'train'))
        with self.assertRaises(ValueError):
            enc.transform(NERDataset([['a']],[['B-NEW']],'test'))


@unittest.skipIf(torch is None, 'Transformer environment is not installed')
class TransformerCoverageTests(unittest.TestCase):
    def test_overflow_reconstructs_all_words_and_subwords(self):
        from train_biobert import encode_split, predict_to_word_tags
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root:
            vocab = Path(root)/'vocab.txt'
            vocab.write_text('\n'.join(['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]',
                                       'a','b','c','##c']))
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            words = ['a','b','cc','a','b','cc','a','b','cc','a']
            gold = ['B-DISEASE']+['I-DISEASE']*9
            ds = NERDataset([words],[gold],'synthetic')
            labels = {'O':0,'B-DISEASE':1,'I-DISEASE':2}
            encoded = encode_split(ds,tokenizer,labels,max_length=6)
            self.assertGreater(len(encoded),1)
            logits = np.zeros((len(encoded),6,3))
            for window in range(len(encoded)):
                for position,label in enumerate(encoded[window]['labels']):
                    if label >= 0:
                        logits[window,position,int(label)] = 10
            trainer = SimpleNamespace(predict=lambda _:SimpleNamespace(predictions=logits))
            self.assertEqual(predict_to_word_tags(trainer,encoded,ds,tokenizer,
                             {v:k for k,v in labels.items()}),[gold])
            self.assertEqual(sum(int((encoded[i]['labels']!=-100).sum())
                                 for i in range(len(encoded))),len(words))


if __name__ == '__main__':
    unittest.main()
