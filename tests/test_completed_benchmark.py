"""Integrity checks for the reviewed aggregate (no corpus or model downloads)."""
import hashlib
import json
from pathlib import Path
import statistics
import unittest

REPORT = Path(__file__).resolve().parents[1] / "docs/benchmarks/ncbi-official-2026-12-27"

class CompletedBenchmarkTests(unittest.TestCase):
    def test_complete_run_inventory_and_aggregate(self):
        report = json.loads((REPORT / "results.json").read_text())
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["verified_runs"], 10)
        self.assertEqual(set(report["models"]), {"naive_bayes", "bilstm", "bilstm_crf", "transformer"})
        self.assertEqual(sum(m["n_runs"] for m in report["models"].values()), 10)
        for name, group in report["models"].items():
            if name != "naive_bayes":
                self.assertEqual([r["seed"] for r in group["runs"]], [41, 42, 43])
                for metric in ("precision", "recall", "f1"):
                    values = [r["metrics"][metric] for r in group["runs"]]
                    self.assertAlmostEqual(group["mean"][metric], statistics.fmean(values))
                    self.assertAlmostEqual(group["population_std"][metric], statistics.pstdev(values))
            for row in group.get("runs", [group]):
                self.assertEqual((row["test_documents"], row["test_tokens"], row["gold_mentions"]), (100, 24495, 960))
                counts = row["entity_counts"]
                tp, fp, fn = [counts[k] for k in ("true_positive", "false_positive", "false_negative")]
                self.assertEqual(tp + fn, 960)
                self.assertAlmostEqual(tp / (tp + fp), row["metrics"]["precision"])
                self.assertAlmostEqual(tp / (tp + fn), row["metrics"]["recall"])
                self.assertAlmostEqual(2 * tp / (2 * tp + fp + fn), row["metrics"]["f1"])

    def test_frozen_plan_wrapper_and_dependency_hashes(self):
        report = json.loads((REPORT / "results.json").read_text())
        digest = lambda name: hashlib.sha256((REPORT / name).read_bytes()).hexdigest()
        self.assertEqual(digest("frozen-execution.json"), report["frozen_plan_sha256"])
        plan = json.loads((REPORT / "frozen-execution.json").read_text())
        self.assertEqual(plan, report["protocol"])
        self.assertEqual(digest("transformer_memory_safe.py"), report["runtime_amendment"]["wrapper_sha256"])
        self.assertEqual(digest("tf-installed.txt"), plan["environment_sha256"]["tensorflow-environment.txt"])
        self.assertEqual(digest("transformers-installed.txt"), plan["environment_sha256"]["transformer-environment.txt"])

if __name__ == "__main__":
    unittest.main()
