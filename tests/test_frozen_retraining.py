import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import run_frozen_retraining as runner


class FrozenRetrainingTest(unittest.TestCase):
    def test_existing_receipt_is_revalidated_without_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            b = root / "artifacts/bundles/bilstm-seed41-a"
            b.mkdir(parents=True)
            (b / "manifest.json").write_text("{}")
            receipt = {"run_kind": "retrained_frozen_protocol", "manifest_sha256": "a" * 64}
            with patch.object(runner, "recovery_receipt", return_value=receipt) as verify, \
                 patch.object(runner.subprocess, "run") as train:
                self.assertEqual(runner.execute(root, root / "repo", root / "official", "bilstm", 41,
                                               Path("python"), root / "pretrained-safe", {}, {}), receipt)
                self.assertEqual(runner.execute(root, root / "repo", root / "official", "bilstm", 41,
                                               Path("python"), root / "pretrained-safe", {}, {}), receipt)
                self.assertEqual(verify.call_count, 2)
                train.assert_not_called()
            self.assertEqual(json.loads((root / "artifacts/receipts/bilstm-seed41.json").read_text()), receipt)

    def test_ambiguous_complete_candidates_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i in range(2):
                b = root / f"artifacts/bundles/bilstm-seed41-{i}"
                b.mkdir(parents=True)
                (b / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Multiple complete candidates"):
                runner.execute(root, root / "repo", root / "official", "bilstm", 41,
                               Path("python"), root / "pretrained-safe", {}, {})

    def test_retrained_cohort_does_not_accept_original_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            b = root / "artifacts/bundles/bilstm-seed41-a"
            b.mkdir(parents=True)
            (b / "manifest.json").write_text("{}")
            with patch.object(runner, "recovery_receipt", return_value={"run_kind": "original_frozen_bundle"}), \
                 self.assertRaisesRegex(ValueError, "Original bundle is not part"):
                runner.execute(root, root / "repo", root / "official", "bilstm", 41,
                               Path("python"), root / "pretrained-safe", {}, {})

    def test_receipt_without_candidate_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipts = root / "artifacts/receipts"
            receipts.mkdir(parents=True)
            (receipts / "bilstm-seed41.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Receipt exists"):
                runner.execute(root, root / "repo", root / "official", "bilstm", 41,
                               Path("python"), root / "pretrained-safe", {}, {})


if __name__ == "__main__":
    unittest.main()
