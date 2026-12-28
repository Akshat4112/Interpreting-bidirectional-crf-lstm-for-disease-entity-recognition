from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from data_loader import load_iob
from run_artifacts import fingerprint
from prepare_official_ncbi import digest
import prepare_official_bc5cdr as bc


def pubtator(pmid="123", suffix="today"):
    # Disease is one token, the ignored chemical is only a word fragment.
    # Both source surfaces are exact. CID references a second concept ID.
    return (f"{pmid}|t|Cold\n{pmid}|a|aspirin {suffix}.\n"
            f"{pmid}\t0\t4\tCold\tDisease\tD1|D2\t\n"
            f"{pmid}\t5\t8\tasp\tChemical\tC1\n"
            f"{pmid}\tCID\tC1\tD2\n")


class BC5CDRTests(unittest.TestCase):
    def test_conversion_only_disease_targets_and_retains_negative_document(self):
        rows = bc.parse_pubtator(pubtator() + "\n456|t|No\n456|a|findings.\n")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].diseases, ((0, 4),))
        self.assertEqual((rows[0].chemicals, rows[0].relations), (1, 1))
        payload, info = bc.convert_records(rows, "dev")
        self.assertEqual(payload, "Cold\tB-DISEASE\naspirin\tO\ntoday\tO\n.\tO\n\nNo\tO\nfindings\tO\n.\tO\n")
        self.assertEqual(info["sequences"], 2)
        self.assertEqual(info["tokens"], 7)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dev.iob"
            path.write_text(payload)
            self.assertEqual(fingerprint(load_iob(path, name="bc5cdr-dev", segment="document")), info)

    def test_bad_rows_are_rejected_even_when_labels_not_used(self):
        raw = pubtator()
        for malformed in (raw.replace("123|a|", "124|a|"),
                          raw.replace("\tChemical\tC1", "\tOther\tC1"),
                          raw.replace("\t8\tasp\t", "\t8\tbad\t"),
                          raw.replace("\tCID\tC1\tD2", "\tCID\tUNKNOWN\tD2"),
                          raw.replace("\tCID\tC1\tD2", "\tUNKNOWN\tC1\tD2"),
                          raw.replace("\tD1|D2\t", "\tD1||D2\t"),
                          raw + "123\tCID\tC1\tD2\n",
                          raw + "123\t0\t4\tCold\tDisease\tD3\n"):
            with self.subTest(malformed=malformed):
                with self.assertRaises(ValueError):
                    bc.parse_pubtator(malformed)
        partial = raw.replace("\t0\t4\tCold\t", "\t0\t3\tCol\t")
        rows = bc.parse_pubtator(partial)
        for split in ("train", "dev", "test"):
            with self.assertRaisesRegex(ValueError, "Non-token-aligned"):
                bc.convert_records(rows, split)

    def test_overlap_checks_are_exact_and_normalized(self):
        self.assertEqual(bc.normalized_content_hash("Ａ  B\nC"), bc.normalized_content_hash("a b c"))
        one = bc.identity_sets([("1", "Ａ  B\nC")])
        two = bc.identity_sets([("2", "a b c")])
        with self.assertRaisesRegex(ValueError, "0/1"):
            bc.require_disjoint(one, two)
        with self.assertRaisesRegex(ValueError, "1/0"):
            bc.require_disjoint(one, bc.identity_sets([("1", "other content")]))
        with self.assertRaisesRegex(ValueError, "Duplicate PMID"):
            bc.identity_sets([("1", "test"), ("1", "test")])
        with self.assertRaisesRegex(ValueError, "Duplicate normalized"):
            bc.identity_sets([("1", "Ａ  B\nC"), ("2", "a b c")])
        self.assertEqual(bc.require_disjoint(one, bc.identity_sets([("2", "other content")])),
                         {"pmid_overlap": 0, "normalized_exact_text_overlap": 0})

    def test_end_to_end_preflight_and_hash_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, archives = root / "source", root / "archives"
            source.mkdir(); archives.mkdir()
            (source / "README.txt").write_bytes(b"fixture readme")
            cdr_sources, cdr_counts, derived = {}, {}, {}
            ncbi_sources, ncbi_counts = {}, {}
            for i, split in enumerate(("train", "dev", "test")):
                raw = pubtator(str(100+i), suffix=split).encode()
                fn = f"CDR-{split}.txt"
                (source / fn).write_bytes(raw)
                cdr_sources[split] = fn, digest(raw)
                cdr_counts[split] = (1, 1, 1, 1)
                data, info = bc.convert_records(bc.parse_pubtator(raw.decode()), split)
                derived[split] = info["tokens"], digest(data.encode()), info["sha256"]
                fn = f"NCBI-{split}.zip"
                path = archives / fn
                with zipfile.ZipFile(path, "w") as z:
                    z.writestr(fn.replace(".zip", ".txt"), f"{200+i}|t|Different\n{200+i}|a|document {split}.\n")
                ncbi_sources[split] = fn, digest(path.read_bytes())
                ncbi_counts[split] = (1, 1, 0)
            with patch.multiple(bc, SOURCES=cdr_sources, COUNTS=cdr_counts, DERIVED=derived,
                                README_SHA=digest(b"fixture readme"), NCBI_SOURCES=ncbi_sources,
                                NCBI_COUNTS=ncbi_counts):
                out = root / "out"
                manifest = bc.prepare(source, archives, out)
                self.assertEqual(len(manifest["overlap"]), 12)
                self.assertTrue(all(v == {"pmid_overlap": 0, "normalized_exact_text_overlap": 0}
                                    for v in manifest["overlap"].values()))
                self.assertEqual(manifest["training_status"], "not_run")
                self.assertEqual(manifest["explanation_status"], "not_run")
                for split in ("train", "dev", "test"):
                    ds = load_iob(out / f"{split}.iob", segment="document")
                    self.assertEqual(fingerprint(ds)["sha256"], derived[split][2])
                with self.assertRaises(FileExistsError):
                    bc.prepare(source, archives, out)
                with patch.object(bc, "DERIVED", {**derived, "test": (0, "wrong", "wrong")}):
                    bad = root / "bad"
                    with self.assertRaisesRegex(ValueError, "derived split fingerprint"):
                        bc.prepare(source, archives, bad)
                    self.assertFalse(bad.exists())
                (source / cdr_sources["test"][0]).write_bytes(b"changed")
                bad = root / "source-mismatch"
                with self.assertRaisesRegex(ValueError, "BC5CDR source hash"):
                    bc.prepare(source, archives, bad)
                self.assertFalse(bad.exists())
                (archives / ncbi_sources["test"][0]).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "NCBI archive hash"):
                    bc.prepare(source, archives, root / "archive-mismatch")


if __name__ == "__main__":
    unittest.main()
