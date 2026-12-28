import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import checkpoint_recovery as recovery
from data_loader import NERDataset
from run_artifacts import fingerprint


class RecoveryMetadataTest(unittest.TestCase):
    def setUp(self):
        self.report = recovery.load_report()
        self.datasets = {split: NERDataset([[split]], [["O"]], split)
                         for split in ("train", "dev", "test")}
        self.original = self.report["models"]["bilstm_crf"]["runs"][0]
        self.manifest = {
            "model_kind": "bilstm_crf", "seed": 41,
            "code": {"commit": self.report["source_commit"], "working_tree_dirty": False},
            "splits": {s: fingerprint(ds) for s, ds in self.datasets.items()},
            "hyperparameters": copy.deepcopy(self.original["hyperparameters"]),
            "evaluation": copy.deepcopy(self.original["evaluation"]),
            "software": copy.deepcopy(self.original["software"]),
        }

    def verify(self):
        return recovery.verify_retrained_metadata(self.manifest, self.report, self.datasets)

    def test_exact_frozen_config(self):
        self.assertEqual(self.verify(), self.original)

    def test_source_dirty(self):
        self.manifest["code"]["working_tree_dirty"] = True
        with self.assertRaisesRegex(ValueError, "Training source"):
            self.verify()

    def test_reject_wrong_normalized_data(self):
        self.manifest["splits"]["test"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "test: manifest split mismatch"):
            self.verify()

    def test_wrong_seed(self):
        self.manifest["seed"] = True
        with self.assertRaisesRegex(ValueError, "Unexpected model/seed"):
            self.verify()

    def test_config_violations(self):
        self.manifest["hyperparameters"]["epochs"] = 1
        with self.assertRaisesRegex(ValueError, "hyperparameter mismatch"):
            self.verify()

    def test_runtime_violations(self):
        self.manifest["software"]["python"] = "3.12.16"
        with self.assertRaisesRegex(ValueError, "python: package/runtime version mismatch"):
            self.verify()

    def test_dev_selection_wrong(self):
        selected = self.manifest["evaluation"]["selected_epoch"]
        self.manifest["evaluation"]["selected_epoch"] = 1 if selected != 1 else 2
        with self.assertRaisesRegex(ValueError, "minimum dev loss"):
            self.verify()

    def test_report_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "results.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Original report digest mismatch"):
                recovery.load_report(path)

    def test_distinct_retrained_receipt(self):
        self.manifest["artifacts"] = {"model.keras": "d" * 64}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(recovery, "verify_official", return_value=self.datasets), \
             patch.object(recovery, "validate_manifest", return_value=self.manifest), \
             patch.object(recovery, "digest_file") as digester, \
             patch.object(recovery, "verify_metrics", return_value={"precision": 0.1, "recall": 0.2, "f1": 0.15}), \
             patch.object(recovery, "load_report", return_value=self.report):
            digester.return_value = "a" * 64
            result = recovery.recovery_receipt("unused", tmp)
        self.assertEqual(result["run_kind"], "retrained_frozen_protocol")
        self.assertFalse(result["manifest_equals_original"])
        self.assertEqual(result["manifest_sha256"], "a" * 64)
        self.assertEqual(result["original_manifest_sha256"], self.original["manifest_sha256"])

    def test_original_digest_must_bind_original_artifacts(self):
        self.manifest["artifacts"] = {"model.keras": "d" * 64}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(recovery, "verify_official", return_value=self.datasets), \
             patch.object(recovery, "validate_manifest", return_value=self.manifest), \
             patch.object(recovery, "digest_file", return_value=self.original["manifest_sha256"]), \
             patch.object(recovery, "load_report", return_value=self.report):
            with self.assertRaisesRegex(ValueError, "Original artifact map mismatch"):
                recovery.recovery_receipt("unused", tmp)


if __name__ == "__main__":
    unittest.main()
