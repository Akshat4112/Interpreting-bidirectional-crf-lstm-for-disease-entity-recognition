import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from prepare_official_ncbi import parse_pubtator, bio_tokens, prepare


class OfficialCorpusTests(unittest.TestCase):
    def test_exact_span_alignment_and_no_label_informed_token_boundary(self):
        docs = parse_pubtator('123|t|Title\n123|a|A lung disease.\n123\t8\t20\tlung disease\tSpecificDisease\tMESH:1')
        _, content, spans, exceptions = docs[0]
        gold, _ = bio_tokens(content, spans)
        unlabeled, _ = bio_tokens(content, [])
        self.assertEqual([x[0] for x in gold], [x[0] for x in unlabeled])
        self.assertEqual(gold, [('Title','O'), ('A','O'), ('lung','B-DISEASE'), ('disease','I-DISEASE'), ('.','O')])
        self.assertEqual(exceptions, [])

    def test_reject_unknown_surface_discrepancy(self):
        with self.assertRaisesRegex(ValueError, 'surface/offset'):
            parse_pubtator('123|t|Title\n123|a|A lung disease.\n123\t8\t20\twrong\tSpecificDisease\tMESH:1')

    def test_reject_partial_tokens_and_overlaps(self):
        with self.assertRaisesRegex(ValueError, 'Non-token-aligned'):
            bio_tokens('disorder', [(0, 7)], pmid='123', split='test')
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            parse_pubtator('123|t|Title\n123|a|lung disease\n123\t6\t10\tlung\tSpecificDisease\tMESH:1\n123\t6\t18\tlung disease\tSpecificDisease\tMESH:2')

    def test_hash_failure_creates_no_outputs(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            (p / 'NCBItrainset_corpus.zip').write_bytes(b'wrong input')
            with self.assertRaisesRegex(ValueError, 'source hash'):
                prepare(p, p / 'out')
            self.assertFalse((p / 'out').exists())


if __name__ == '__main__':
    unittest.main()
