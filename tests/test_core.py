import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from data_loader import load_iob, iob1_to_iob2
from Evaluation import evaluate


class CoreTests(unittest.TestCase):
    def test_pipe_tag_normalization_and_blank_boundary(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'sample.iob'
            path.write_text('disease\t|B-DISEASE\n.\t|O\n\nnormal\t|O\n')
            ds = load_iob(str(path))
            self.assertEqual(ds.sentences,[['disease','.'],['normal']])
            self.assertEqual(ds.tags,[['B-DISEASE','O'],['O']])

    def test_iob1_conversion(self):
        self.assertEqual(iob1_to_iob2([['I-X','I-X','O','I-Y']]),
                         [['B-X','I-X','O','B-Y']])

    def test_entity_metric_is_not_dominated_by_o_tokens(self):
        gold = [['O']*100+['B-DISEASE','I-DISEASE']]
        with contextlib.redirect_stdout(io.StringIO()):
            wrong = evaluate(gold,[['O']*102],print_report=False)
            correct = evaluate(gold,gold,print_report=False)
        self.assertEqual(wrong['f1'],0)
        self.assertEqual(correct['f1'],1)

    def test_misalignment_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([['O','O']],[['O']],print_report=False)


if __name__ == '__main__':
    unittest.main()
