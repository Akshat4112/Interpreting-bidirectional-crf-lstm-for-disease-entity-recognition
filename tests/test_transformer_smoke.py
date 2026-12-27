from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
try:
    import torch
    import transformers
except ImportError:
    torch = None


@unittest.skipIf(torch is None,'Transformer environment is not installed')
class TransformerSmokeTests(unittest.TestCase):
    def test_training_arguments_and_offline_training_step(self):
        from transformers import BertConfig, BertForTokenClassification, Trainer, set_seed
        from train_biobert import make_training_arguments
        set_seed(42)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(output_dir=root,epochs=1,batch_size=2,
                                   learning_rate=3e-5,seed=42)
            training = make_training_arguments(args,has_dev=False)
            training.disable_tqdm = True
            model = BertForTokenClassification(BertConfig(
                vocab_size=12, hidden_size=8, intermediate_size=16,
                num_hidden_layers=1,num_attention_heads=2,num_labels=3))
            example = {'input_ids':torch.tensor([2,5,6,3]),
                       'attention_mask':torch.ones(4,dtype=torch.long),
                       'labels':torch.tensor([-100,1,2,-100])}
            trainer = Trainer(model=model,args=training,train_dataset=[example,example])
            self.assertTrue(np.isfinite(trainer.train().training_loss))


if __name__ == '__main__':
    unittest.main()
