from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from explainers.local_surrogate import positional_lime, positional_lime_diagnostics
from explainers.quality_controls import (
    attribution_agreement, baseline_comparison, cluster_bootstrap, ig_completeness,
    parameter_sanity, perturbation_controls, seed_stability, summarize_metric_rows,
)
from report_explanation_quality import _strict_json, main


class FaithfulnessTests(unittest.TestCase):
    def test_exact_oracle_controls_and_budget(self):
        calls = []
        def score(masks):
            calls.append(masks.copy())
            return .1 + masks @ np.array([.5,.1,.2])
        report = perturbation_controls(["same","same","third"], [.5,.1,.2],score)
        self.assertTrue(report["ranking_informative"])
        json.dumps(report, allow_nan=False)
        c = report["curves"]
        np.testing.assert_allclose(c["magnitude"]["deletion_curve"],[.9,.4,.2,.1])
        np.testing.assert_allclose(c["magnitude"]["insertion_curve"],[.1,.6,.8,.9])
        # Uniform x axis [0,1/3,2/3,1] trapezoid oracle.
        self.assertAlmostEqual(c["magnitude"]["deletion_auc"], (.9+.8+.4+.1)/6)
        self.assertAlmostEqual(c["magnitude"]["insertion_auc"], (.1+1.2+1.6+.9)/6)
        self.assertGreater(c["advantage_over_least"]["deletion_auc"],0)
        self.assertGreater(c["advantage_over_least"]["insertion_auc"],0)
        self.assertEqual(len(calls),10)  # two main/control orders, three random, each two curves.
        for deletion, insertion in zip(calls[::2],calls[1::2]):
            self.assertEqual(deletion.shape,(4,3))
            np.testing.assert_array_equal(deletion.sum(axis=1),[3,2,1,0])
            np.testing.assert_array_equal(insertion,~deletion)
        self.assertEqual(c["magnitude"]["top_k"]["5"]["effective_k"],3)
        self.assertAlmostEqual(c["magnitude"]["top_k"]["5"]["deletion_drop"],.8)
        self.assertEqual(report,perturbation_controls(["same","same","third"],[.5,.1,.2],score))

    def test_signed_negative_perturbation_and_tie(self):
        weight = np.array([-.4,.2,.1])
        result = perturbation_controls(["a","b","c"],weight,lambda m: .5+m@weight,signed=True)
        c=result["curves"]
        self.assertGreater(c["magnitude"]["deletion_curve"][1],c["magnitude"]["deletion_curve"][0])
        self.assertLess(c["signed_descending"]["deletion_curve"][1],c["signed_descending"]["deletion_curve"][0])
        tied=perturbation_controls(["a","b"],[1.,1.],lambda m: .1+m@np.array([.5,.1]))
        self.assertFalse(tied["ranking_informative"])
        self.assertEqual(tied["curves"]["magnitude"],tied["curves"]["least"])
        self.assertAlmostEqual(tied["curves"]["magnitude"]["deletion_curve"][1],.2)

    def test_nonprobability_shape_and_endpoint_rejection(self):
        for score in (lambda m: np.full(len(m),1.01),lambda m: np.zeros((len(m),1)),
                      lambda m: np.full(len(m),np.nan)):
            with self.assertRaisesRegex(ValueError,"probability"):
                perturbation_controls(["a","b"],[1,2],score)
        with self.assertRaisesRegex(ValueError,"unsigned"):
            perturbation_controls(["a","b"],[-1,2],lambda m:np.zeros(len(m)))
        inconsistent=iter([.1,.2,.3,.4])
        with self.assertRaisesRegex(ValueError,"endpoints"):
            perturbation_controls(["a","b"],[1,2],lambda m:np.full(len(m),next(inconsistent)))
        constant=perturbation_controls(["a","b"],[1,2],lambda m:np.full(len(m),.4))
        self.assertAlmostEqual(constant["curves"]["magnitude"]["gap"],0)
        self.assertTrue(constant["ranking_informative"])

    def test_baseline_and_randomization_diagnostics(self):
        original=perturbation_controls(["a","b"],[.2,.3],lambda m:.2+m@np.array([.2,.3]))
        alternative=perturbation_controls(["a","b"],[.1,.2],lambda m:.4+m@np.array([.1,.2]))
        self.assertAlmostEqual(baseline_comparison(original,alternative)["change_baseline_probability"],.2)
        self.assertAlmostEqual(parameter_sanity([1,2],[2,1],signed=False)["magnitude_spearman"],-1)


class LocalDiagnosticTests(unittest.TestCase):
    def test_lime_disjoint_masks_and_oracle(self):
        calls=[]
        def score(m):
            calls.append(m.copy())
            return .15+m@np.array([.2,-.1,.03,.04,.05,.06,.07,.08])
        d=positional_lime_diagnostics(8,score,seed=41,n_samples=32,validation_samples=24)
        self.assertEqual(len(calls),2)
        self.assertEqual(d["surrogate_fit_count"],42)
        self.assertEqual(d["surrogate_validation_count"],24)
        self.assertFalse({x.tobytes() for x in calls[0]} & {x.tobytes() for x in calls[1]})
        self.assertEqual(len({x.tobytes() for x in calls[1]}),24)
        self.assertEqual(d["attributions"],positional_lime(8,score,seed=41,n_samples=32))
        self.assertLess(d["surrogate_weighted_rmse"],.03)
        self.assertGreater(d["surrogate_weighted_r2"],.9)
        self.assertEqual(d,positional_lime_diagnostics(8,score,seed=41,n_samples=32,validation_samples=24))

    def test_lime_exhausted_and_constant(self):
        d=positional_lime_diagnostics(1,lambda m:np.full(len(m),.2),n_samples=2)
        self.assertEqual(d["surrogate_validation_count"],0)
        self.assertIsNone(d["surrogate_weighted_rmse"])
        self.assertIsNone(d["surrogate_weighted_r2"])
        self.assertIsNone(d["surrogate_fit_weighted_r2"])
        self.assertAlmostEqual(d["surrogate_fit_weighted_rmse"],0)

    def test_ig_oracle_and_seed_stability(self):
        d=ig_completeness([.3,-.1,.2],.6,.2)
        self.assertAlmostEqual(d["ig_absolute_residual"],0)
        self.assertAlmostEqual(ig_completeness([.3],.6,.2)["ig_signed_residual"],-.1)
        result=seed_stability({41:[1.,-2.,3.],42:[-1.,2.,3.],43:None},signed=True)
        self.assertFalse(result["all_seeds_scored"])
        self.assertEqual(result["seeds_scored"],2)
        self.assertAlmostEqual(result["pairs"][0]["magnitude_spearman"],1)
        self.assertAlmostEqual(result["pairs"][0]["sign_agreement"],1/3)
        self.assertEqual(result["pairs"][1]["status"],"missing_or_failed")
        const=attribution_agreement([0,0],[1,2],signed=False)
        self.assertFalse(const["magnitude_valid"])
        self.assertIsNone(const["magnitude_spearman"])
        self.assertNotIn("sign_agreement",const)


class StatisticalTests(unittest.TestCase):
    def test_document_bootstrap_ratio_oracle_and_reproducibility(self):
        records=[("a",0.),("a",0.),("b",1.)]
        d=cluster_bootstrap(records,draws=1000,seed=10)
        self.assertAlmostEqual(d["mean"],1/3)
        self.assertEqual(d["n_documents"],2)
        self.assertEqual(d["n_targets"],3)
        self.assertEqual(d["ci_low"],0.)
        self.assertEqual(d["ci_high"],1.)
        self.assertEqual(d,cluster_bootstrap(list(reversed(records)),draws=1000,seed=10))
        self.assertIsNone(cluster_bootstrap([("a",.1),("a",.2)])["ci_high"])
        self.assertEqual(cluster_bootstrap([("a",.1),("b",.1)])["interval_status"],"degenerate")

    @staticmethod
    def row(method,target,doc,status,value,**kwargs):
        return dict(dataset="ncbi",split="dev",checkpoint_id="run-1",baseline="UNK",bucket="all",
                    metric="gap",target_label="B-DISEASE",method=method,target_id=target,
                    document_id=doc,status=status,value=value,**kwargs)

    def records(self):
        return [self.row("a","t1","d1","scored",.3),self.row("b","t1","d1","scored",.1),
                self.row("a","t2","d1","failed",None),self.row("b","t2","d1","scored",.4),
                self.row("a","t3","d2","scored",.1),self.row("b","t3","d2","scored",.2),
                self.row("a","t4","d2","undefined",None), self.row("b","t4","d2","failed",None),
                self.row("a","t5","d3","scored",.8)]

    def test_pairing_missing_failure_and_grouping(self):
        s=summarize_metric_rows(self.records(),draws=100)
        a,b=s["summaries"]
        self.assertEqual(a["eligible_targets"],5)
        self.assertEqual(a["failed"],1)
        self.assertEqual(a["undefined"],1)
        self.assertEqual(b["missing"],1)
        p=s["paired_contrasts"][0]
        self.assertEqual(p["common_scored"],2)
        self.assertEqual(p["not_common_scored"],3)
        self.assertEqual(p["n_documents"],2)
        self.assertAlmostEqual(p["mean"],.05)
        self.assertEqual(s["multiplicity"],"exploratory_unadjusted_no_significance_claim")
        different=dict(self.records()[0],checkpoint_id="run-2")
        self.assertEqual(len(summarize_metric_rows(self.records()+[different],draws=100)["summaries"]),3)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            summarize_metric_rows(self.records()+[self.records()[0]])
        bad=dict(self.records()[0],method="c",target_label="O")
        with self.assertRaisesRegex(ValueError,"identity"):
            summarize_metric_rows(self.records()+[bad])
        with self.assertRaisesRegex(ValueError,"null"):
            summarize_metric_rows([dict(self.records()[0],status="failed")])

    def test_identity_across_metrics_buckets_and_baselines(self):
        row = self.records()[0]
        for dimension, value in (("metric", "deletion_auc"), ("bucket", "negative"),
                                 ("baseline", "MASK")):
            other = dict(row, **{dimension: value})
            # Legitimate strata remain separate, not pooled.
            self.assertEqual(len(summarize_metric_rows([row, other], draws=2)["summaries"]), 2)
            for field, corrupt in (("document_id", "other-doc"), ("target_label", "O")):
                with self.subTest(dimension=dimension, field=field):
                    with self.assertRaisesRegex(ValueError, "target identity"):
                        summarize_metric_rows([row, dict(other, **{field: corrupt})], draws=2)
        # Reused local target IDs from other checkpoints/splits/datasets are not
        # assumed to name the same prediction or document.
        for dimension, value in (("checkpoint_id", "run-2"), ("split", "test"),
                                 ("dataset", "independent-fixture")):
            other = dict(row, target_label="O", document_id="other-doc", **{dimension: value})
            self.assertEqual(len(summarize_metric_rows([row, other], draws=2)["summaries"]), 2)

    def test_non_object_and_omitted_null_rejected(self):
        with self.assertRaisesRegex(ValueError, "object"):
            summarize_metric_rows([[]])
        for status in ("failed", "undefined"):
            row = dict(self.records()[0], status=status, value=None)
            self.assertEqual(summarize_metric_rows([row], draws=2)["summaries"][0][status], 1)
            del row["value"]
            with self.assertRaisesRegex(ValueError, "explicit status and value"):
                summarize_metric_rows([row])
        row = dict(self.records()[0])
        del row["status"]
        with self.assertRaisesRegex(ValueError, "explicit status and value"):
            summarize_metric_rows([row])

    def test_strict_json_rejects_duplicate_members_and_nonfinite_constants(self):
        self.assertEqual(_strict_json(b'{"a":1,"b":{"c":null}}'), {"a":1,"b":{"c":None}})
        for raw in (b'{"status":"failed","status":"scored"}',
                    b'{"bootstrap":{"seed":41,"seed":42}}'):
            with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                _strict_json(raw)
        for raw in (b'{"value":NaN}', b'{"value":Infinity}', b'{"value":-Infinity}'):
            with self.assertRaisesRegex(ValueError, "nonfinite JSON"):
                _strict_json(raw)

    def test_report_cli_rejects_ambiguous_json_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"input.jsonl"
            output = Path(tmp)/"report.json"
            good = json.dumps(self.records()[0])
            source.write_text(good[:-1] + ', "target_label": "O"}')
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    main(["--input",str(source),"--output",str(output)])
                self.assertEqual(exc.exception.code, 2)
            self.assertFalse(output.exists())
            source.write_text(good)
            config = Path(tmp)/"config.json"
            config.write_text('{"schema_version":1,"bootstrap":{"seed":41,"seed":42}}')
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    main(["--input",str(source),"--output",str(output),"--config",str(config)])
                self.assertEqual(exc.exception.code, 2)
            self.assertFalse(output.exists())

    def test_report_cli_writes_fingerprints_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"input.jsonl"
            source.write_text("\n".join(json.dumps(r) for r in self.records()))
            output=Path(tmp)/"report.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--input",str(source),"--output",str(output)]),0)
            result=json.loads(output.read_text())
            self.assertEqual(len(result["input_sha256"]),64)
            self.assertEqual(len(result["config_sha256"]),64)
            self.assertEqual(result["input_metric_rows"],9)
            with self.assertRaises(FileExistsError):
                main(["--input",str(source),"--output",str(output)])


if __name__ == "__main__":
    unittest.main()
