import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from explainers.quality_controls import perturbation_controls
from report_explanation_examples import (BUCKETS,analysis_rows,expected_methods,run_report,
                                         select_examples,validate_attempts,verify_completion)


def fixture(kind="transformer"):
    targets=[]
    attempts=[]
    for i,bucket in enumerate(("exact_match","exact_match","missed_mention")):
        t={"target_id":f"dev:{i}:3","split":"dev","document_idx":i,"word_idx":3,
           "target_label":"O" if i==2 else "B-DISEASE","gold_label":"B-DISEASE",
           "buckets":[bucket,"matched_negative"] if i==0 else [bucket],"selected_for":[bucket]}
        targets.append(t)
        for method,seed in expected_methods(kind):
            v=([.5,.1,.2] if i!=1 else [.1,.5,.2])
            if method=="lime":
                v=[.1,.3,-.05]
            if method=="attention":
                v=[.2,.3,.5]
            controls=perturbation_controls(["secret-raw-word","abc","xyz"],v,
                                           lambda masks:.1+masks@np.array([.5,.1,.2]),signed=method!="attention")
            attempts.append({"target_id":t["target_id"],"target_label":t["target_label"],
                "model_kind":kind,"model_seed":41,"checkpoint_id":"a"*64,"split":"dev",
                "method":method,"seed":seed,"status":"scored","attributions":v,
                "word_positions":[2,3,4],"target_local_idx":1,"controls":controls,
                "diagnostics":{"surrogate_weighted_r2":.7,"surrogate_weighted_rmse":.03,"ig_absolute_residual":.01},
                "words":["secret-raw-word","abc","xyz"]})
    selected={b:sum(b in t["selected_for"] for t in targets) for b in BUCKETS}
    candidates={**selected,"matched_negative":2}
    plan={"protocol_id":"ncbi-official-explainability-v1","split":"dev","model_kind":kind,"model_seed":41,
          "targets":targets,"expected_methods":[list(x) for x in expected_methods(kind)],"checkpoint_id":"a"*64,"coverage":{"documents":3,"tokens":15,"orphan_predicted_i_tokens":0,
          "selected_counts":selected,"candidate_counts":candidates,"unique_targets":len(targets),
          "negative_match_documents":0,"empty_buckets":[b for b,n in candidates.items() if not n]}}
    return plan,attempts


class ExampleReportTests(unittest.TestCase):
    def test_exact_attempt_inventory_and_selected_for(self):
        plan,a=fixture()
        targets,by_key,rows,checkpoint=analysis_rows(plan,a)
        self.assertEqual(len(by_key),15)
        self.assertEqual(checkpoint,"a"*64)
        self.assertEqual(set(r["bucket"] for r in rows),{"all","exact_match","missed_mention"})
        selected=select_examples(targets,by_key)
        self.assertEqual(len(selected),3)
        self.assertEqual(selected[0][1],"lowest_ig_gap_advantage")
        self.assertEqual(selected[0][2],"dev:1:3")
        self.assertEqual(selected[1][2],"dev:0:3")
        self.assertEqual(selected[2][1],"only_eligible")

    def test_missing_duplicate_wrong_alignment_and_metadata(self):
        plan,a=fixture()
        for rows,reason in [(a[:-1],"missing"),(a+[a[0]],"duplicate")]:
            with self.assertRaisesRegex(ValueError,reason):
                validate_attempts(plan,rows)
        wrong=copy.deepcopy(a);wrong[0]["target_local_idx"]=0
        with self.assertRaisesRegex(ValueError,"alignment"):
            validate_attempts(plan,wrong)
        wrong=copy.deepcopy(a);wrong[0]["word_positions"]=[1,3,4]
        with self.assertRaisesRegex(ValueError,"different visible"):
            validate_attempts(plan,wrong)
        wrong=copy.deepcopy(a);wrong[0]["target_label"]="O"
        with self.assertRaisesRegex(ValueError,"identity"):
            validate_attempts(plan,wrong)
        wrong=copy.deepcopy(a);wrong[0]["checkpoint_id"]="b"*64
        with self.assertRaisesRegex(ValueError,"checkpoint differs"):
            validate_attempts(plan,wrong)
        wrong=copy.deepcopy(a);wrong[0]["controls"]["curves"]["magnitude"]["deletion_auc"]=0.
        with self.assertRaisesRegex(ValueError,"metric"):
            validate_attempts(plan,wrong)
        p=copy.deepcopy(plan);p["coverage"]["selected_counts"]["missed_mention"]=2
        with self.assertRaisesRegex(ValueError,"bucket mismatch"):
            validate_attempts(p,a)

    def test_report_independently_refuses_derived_fields_and_same_mask_drift(self):
        plan, rows=fixture()
        changed=copy.deepcopy(rows)
        changed[0]["controls"]["curves"]["random_mean"]["top_k"]["3"]["deletion_drop"] += .1
        with self.assertRaisesRegex(ValueError,"control metric"):
            validate_attempts(plan,changed)
        # Same endpoints, altered response of interior masks; internally
        # self-consistent curve arithmetic does not establish one scorer.
        changed=copy.deepcopy(rows)
        first=changed[0]
        first["controls"]=perturbation_controls(["fictional"]*3,first["attributions"],
                              lambda masks:.1+masks@np.array([.2,.1,.5]),signed=True)
        with self.assertRaisesRegex(ValueError,"same fixed-target mask"):
            validate_attempts(plan,changed)

    def test_failed_attempts_not_imputed_and_recurrent_has_no_attention(self):
        plan,a=fixture("bilstm_crf")
        self.assertEqual(len(a),12)
        row=next(x for x in a if x["method"]=="ig" and x["target_id"]=="dev:1:3")
        row.update(status="failed",attributions=None,controls=None)
        targets,by_key,rows,_=analysis_rows(plan,a)
        r=next(r for r in rows if r["target_id"]=="dev:1:3" and r["method"]=="ig" and r["metric"]=="gap_magnitude")
        self.assertIsNone(r["value"])
        self.assertEqual(r["status"],"failed")
        self.assertEqual(select_examples(targets,by_key)[0][1],"only_eligible")
        row["attributions"]=[0.,0.,0.]
        with self.assertRaisesRegex(ValueError,"fabricated"):
            validate_attempts(plan,a)

    def test_driver_completion_digests_and_bindings(self):
        plan,a=fixture()
        plan.update(origin="retrained_frozen_protocol",config_id="c"*64)
        canonical=lambda x:json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
        identity=lambda x:hashlib.sha256(canonical(x)).hexdigest()
        for row in a:
            row.update(plan_id=identity(plan),config_id=plan["config_id"],origin=plan["origin"],
                       attempt_id=identity([row["target_id"],row["method"],row["seed"]]),
                       dataset="ncbi",baseline="UNK",alignment={"document_word_indices":[2,3,4]},
                       target_label_id=1 if row["target_label"]=="B-DISEASE" else 0,
                       original_probability=.9,baseline_probability=.1)
            row["record_sha256"]=identity(row)
        raw=b"".join(canonical(row)+b"\n" for row in a)
        sha=hashlib.sha256(raw).hexdigest()
        completion={"plan_id":identity(plan),"checkpoint_id":plan["checkpoint_id"],
                    "origin":plan["origin"],"split":plan["split"],"expected_attempts":len(a),
                    "attempted":len(a),"scored":len(a),"failed":0,"missing":0,"complete":True,
                    "attempts_sha256":sha}
        verify_completion(plan,a,completion,sha)
        with self.assertRaisesRegex(ValueError,"receipt"):
            verify_completion(plan,a,completion,"b"*64)
        wrong=copy.deepcopy(a);wrong[0]["attributions"][0]=.123
        with self.assertRaisesRegex(ValueError,"record digest"):
            verify_completion(plan,wrong,completion,sha)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"requires.*completion"):
                run_report(plan,a,Path(tmp)/"new",source_kind="LOCAL EXPERIMENT (provenance review required)",
                           plan_sha256="1"*64,attempt_sha256=sha)

    def test_report_outputs_are_sanitized_real_xml_and_counts(self):
        plan,a=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"new"
            report=run_report(plan,a,out,source_kind="SYNTHETIC FIXTURE",plan_sha256="1"*64,attempt_sha256="2"*64)
            self.assertEqual(report["source_kind"],"SYNTHETIC FIXTURE")
            self.assertTrue(report["all_attempts_scored"])
            self.assertEqual(report["attempt_counts"]["ig-deterministic"]["scored"],3)
            self.assertTrue((out/"metric-summary.csv").is_file())
            self.assertEqual(len(list(out.glob("example-*.svg"))),3)
            for path in out.iterdir():
                data=path.read_text()
                for forbidden in ("secret-raw-word","dev:0:3","document_idx","word_positions","target_id"):
                    self.assertNotIn(forbidden,data)
                if path.suffix==".svg":
                    ET.fromstring(data)
                    self.assertIn("SYNTHETIC FIXTURE",data)
                    self.assertIn("W2",data)
            with self.assertRaises(FileExistsError):
                run_report(plan,a,out,source_kind="SYNTHETIC FIXTURE",plan_sha256="1"*64,attempt_sha256="2"*64)


if __name__=="__main__":
    unittest.main()
