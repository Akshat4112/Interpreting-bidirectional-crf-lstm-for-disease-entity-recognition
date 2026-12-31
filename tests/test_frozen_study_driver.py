"""Frozen runner restart/gate tests on synthetic, never real-corpus, fixtures."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
from data_loader import NERDataset
from explanation_protocol import load_protocol
from run_artifacts import fingerprint
import run_frozen_explanation_study as driver


def datasets_fixture():
    return {s: NERDataset([[f"{s}_private", "word", "other", "word", "end"]],
                           [["O","B-DISEASE","I-DISEASE","O","O"]], s)
            for s in ("train","dev","test")}


def registration_fixture(kind,seed,config,checkpoint):
    return {"key":f"{kind}-seed{seed}","model_kind":kind,"model_seed":seed,
            "checkpoint_id":driver.identity([kind,seed]),"origin":"original",
            "config_id":driver.identity(config),"checkpoint":str(checkpoint),
            "recreation_receipt":None}


class AnalyticWindow:
    def __init__(self,target,words,kind="bilstm"):
        self.words=words
        self.start,self.stop=0,len(words)
        self.target=SimpleNamespace(label=target["target_label"],label_id=0)
        self.positions=list(range(len(words)))
        self.kind=kind
        self.coefficients=np.linspace(-.04,.06,len(words))
        self.calls=0

    def alignment(self):
        return {"document_word_indices":self.positions,"partial_word_indices":[]}

    def score_masks(self,masks):
        self.calls+=len(masks)
        return (.45+np.asarray(masks)@self.coefficients).tolist()

    def explain(self,method,**kwargs):
        if method=="ig": return self.coefficients.tolist()
        if method=="attention": return np.full(len(self.words),.8/len(self.words)).tolist()
        raise ValueError(method)


class FrozenStudyDriverTests(unittest.TestCase):
    def setUp(self):
        self.protocol=load_protocol()
        self.datasets=datasets_fixture()
        self.config={"test_fixture":True}
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def make_plan(self,kind="bilstm",seed=41,split="dev"):
        reg=registration_fixture(kind,seed,self.config,self.root/f"{kind}-{seed}")
        ds=self.datasets[split]
        return driver.build_plan(reg,split,ds,ds.tags,self.protocol)

    def factory(self,plan):
        return lambda t:AnalyticWindow(t,self.datasets[plan["split"]].sentences[t["document_idx"]],plan["model_kind"])

    def test_exact_attempt_budgets_resume_and_tamper(self):
        for kind,n_methods in (("bilstm",4),("bilstm_crf",4),("transformer",5)):
            with self.subTest(kind=kind):
                plan=self.make_plan(kind)
                folder=self.root/kind
                driver.immutable_json(folder/"plan.json",plan)
                t=plan["targets"][0]; w=self.factory(plan)(t)
                row=driver.score_attempt(plan,t,"lime",41,w,driver.CachedMaskScorer(w),
                                         driver.window_alignment(w,t,kind),self.protocol)
                first=folder/"attempts"/f"{row['attempt_id']}.json"
                driver.immutable_json(first,row); old=first.read_bytes()
                result=driver.run_phase(folder,plan,self.factory(plan),self.protocol)
                self.assertTrue(result["complete"])
                self.assertEqual(result["expected_attempts"],len(plan["targets"])*n_methods)
                self.assertEqual(first.read_bytes(),old)
                self.assertNotIn(b"_private",(folder/"attempts.jsonl").read_bytes())
                rows,_=driver.collect_attempts(folder,plan)
                self.assertTrue(all(r["target_label"]==next(t["target_label"] for t in plan["targets"] if t["target_id"]==r["target_id"]) for r in rows))
                self.assertTrue(all(r["diagnostics"] and (r["controls"] is not None)==(r["method"]!="lime" or r["seed"]==42) for r in rows))
                again=driver.run_phase(folder,plan,lambda _:self.fail("resume re-evaluated existing attempt"),self.protocol)
                self.assertEqual(result,again)
                first.write_bytes(old.replace(b'"status":"scored"',b'"status":"failed"'))
                with self.assertRaisesRegex(ValueError,"digest mismatch"):
                    driver.collect_attempts(folder,plan)

    def test_rehashed_control_derivation_and_cross_method_mask_drift_refused_on_resume(self):
        plan=self.make_plan()
        target=plan["targets"][0]
        folder=self.root/"mask-audit"
        a=self.factory(plan)(target)
        lime=driver.score_attempt(plan,target,"lime",42,a,driver.CachedMaskScorer(a),
                                  driver.window_alignment(a,target,plan["model_kind"]),self.protocol)
        self.assertEqual(lime["status"],"scored")
        path=folder/"attempts"/f"{lime['attempt_id']}.json"
        driver.immutable_json(path,lime)
        forged=driver.load_json(path)
        forged["controls"]["curves"]["advantage_over_least"]["gap"] += .1
        forged=driver.record_with_digest({k:v for k,v in forged.items() if k!="record_sha256"})
        path.unlink()
        driver.immutable_json(path,forged)
        with self.assertRaisesRegex(ValueError,"control metric"):
            driver.collect_attempts(folder,plan)
        path.unlink()
        driver.immutable_json(path,lime)
        # Separate execution with an incompatible scoring function but the same
        # exact target frame and endpoints. Each receipt validates individually;
        # shared fixed-mask probabilities must still agree on resume.
        b=self.factory(plan)(target)
        b.coefficients=b.coefficients[::-1].copy()
        ig=driver.score_attempt(plan,target,"ig",42,b,driver.CachedMaskScorer(b),
                                driver.window_alignment(b,target,plan["model_kind"]),self.protocol)
        self.assertEqual(ig["status"],"scored")
        self.assertAlmostEqual(lime["original_probability"],ig["original_probability"])
        self.assertAlmostEqual(lime["baseline_probability"],ig["baseline_probability"])
        driver.immutable_json(folder/"attempts"/f"{ig['attempt_id']}.json",ig)
        with self.assertRaisesRegex(ValueError,"same fixed-target mask"):
            driver.collect_attempts(folder,plan)

    def test_driver_receipts_feed_sanitized_report_cli(self):
        from report_explanation_examples import main as report_main
        plan=self.make_plan("transformer")
        directory=self.root/"complete"; output=self.root/"sanitized"
        self.assertTrue(driver.run_phase(directory,plan,self.factory(plan),self.protocol)["complete"])
        status=report_main(["--plan",str(directory/"plan.json"),
                            "--attempts",str(directory/"attempts.jsonl"),
                            "--completion",str(directory/"completion.json"),
                            "--source-kind","SYNTHETIC FIXTURE","--out",str(output)])
        self.assertEqual(status,0)
        report=driver.load_json(output/"report.json")
        self.assertTrue(report["completion_verified"] and report["all_attempts_scored"])
        self.assertTrue(report["summaries"] and report["examples"])
        for path in output.iterdir():
            self.assertNotIn("_private",path.read_text())
            self.assertNotIn("dev:0:",path.read_text())

    def test_failure_is_counted_no_zero_vectors(self):
        plan=self.make_plan()
        def fail(_): raise ValueError("bad context")
        summary=driver.run_phase(self.root/"failure",plan,fail,self.protocol)
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["failed"],summary["expected_attempts"])
        rows,_=driver.collect_attempts(self.root/"failure",plan)
        self.assertTrue(all(r["attributions"] is None and r["status"]=="failed" for r in rows))
        self.assertEqual(summary["missing"],0)

    def test_cohort_gate_requires_every_attempt_then_freezes_test_plans(self):
        regs={}; last=None
        for key in driver.model_keys(self.protocol):
            kind,seed=key.rsplit("-seed",1); seed=int(seed)
            checkpoint=self.root/"models"/key
            ds=self.datasets["test"]
            driver.immutable_json(checkpoint/"predictions.json",{"y_true":ds.tags,"y_pred":ds.tags})
            reg=registration_fixture(kind,seed,self.config,checkpoint)
            regs[key]=reg; directory=self.root/key
            driver.immutable_json(directory/"registration.json",reg)
            driver.immutable_json(directory/"explanation-runtime.json",{"fixture":True})
            plan=driver.build_plan(reg,"dev",self.datasets["dev"],self.datasets["dev"].tags,self.protocol)
            driver.immutable_json(directory/"dev"/"canonical-predictions.json",
                {"checkpoint_id":reg["checkpoint_id"],"split":"dev","tags":self.datasets["dev"].tags})
            driver.immutable_json(directory/"dev"/"plan.json",plan)
            last=(directory,plan)
        def verified(path,receipt,datasets,protocol,config):
            return {},regs[Path(path).name]
        with patch.object(driver,"verify_checkpoint",side_effect=verified):
            cohort=driver.cohort_gate(self.root,self.protocol,self.config,self.datasets)
            driver.immutable_json(self.root/"frozen-dev-cohort.json",cohort)
            with self.assertRaisesRegex(ValueError,"development pilot incomplete"):
                driver.freeze_gate(self.root,self.protocol,self.config,self.datasets)
            for key,reg in regs.items():
                d=self.root/key/"dev"; plan=driver.load_json(d/"plan.json")
                result=driver.run_phase(d,plan,self.factory(plan),self.protocol)
                self.assertTrue(result["complete"])
            frozen=driver.freeze_gate(self.root,self.protocol,self.config,self.datasets)
            self.assertTrue(frozen["all_dev_passed"])
            self.assertEqual(set(frozen["test_plans"]),set(regs))
            for plan in frozen["test_plans"].values():
                self.assertTrue(all(t["target_id"].startswith("test:") for t in plan["targets"]))
            driver.immutable_json(self.root/"frozen-test-plan.json",frozen)
            self.assertEqual(frozen,driver.freeze_gate(self.root,self.protocol,self.config,self.datasets))
            d,plan=last
            one=next((d/"dev"/"attempts").glob("*.json")); one.unlink()
            with self.assertRaisesRegex(ValueError,"development pilot incomplete"):
                driver.freeze_gate(self.root,self.protocol,self.config,self.datasets)

    def test_cli_test_without_freeze_never_loads_checkpoint(self):
        with patch.object(driver,"verify_corpus",return_value=(self.datasets,{})), \
             patch.object(driver,"engine_config",return_value=self.config), \
             patch.object(driver,"verify_checkpoint") as check:
            status=driver.main(["run","--data-root",str(self.root),"--archives",str(self.root),
                    "--out-dir",str(self.root/"out"),"--checkpoint",str(self.root/"fake"),"--split","test"])
        self.assertEqual(status,2);check.assert_not_called()
        self.assertEqual(len(list((self.root/"out"/"setup-failures").glob("*.json"))),1)

    def test_cached_masks_are_position_specific(self):
        plan=self.make_plan();w=self.factory(plan)(plan["targets"][0]);s=driver.CachedMaskScorer(w)
        a=np.eye(5,dtype=bool); scores=s(a); self.assertEqual(w.calls,5)
        self.assertEqual(s(a[::-1]),scores[::-1]);self.assertEqual(w.calls,5)
        self.assertNotEqual(scores[0],scores[1])

    def test_atomic_config_refuses_changes(self):
        p=self.root/"config.json";driver.immutable_json(p,{"x":1});driver.immutable_json(p,{"x":1})
        with self.assertRaises(ValueError):driver.immutable_json(p,{"x":2})
        self.assertEqual(driver.load_json(p),{"x":1})


try:
    import torch
    import transformers
    import captum
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"Transformer optional")
class RealTransformerSyntheticDriverTests(unittest.TestCase):
    def test_partial_boundary_transformer_methods_and_controls(self):
        from transformers import BertConfig,BertForTokenClassification,BertTokenizerFast
        from explainers.document_window import DocumentWindowIndex
        torch.manual_seed(7);torch.set_num_threads(1)
        labels={"O":0,"B-DISEASE":1,"I-DISEASE":2}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);vocab=root/"vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nalpha\nbeta\n##s\n")
            tokenizer=BertTokenizerFast(vocab_file=str(vocab),do_lower_case=True)
            model=BertForTokenClassification(BertConfig(vocab_size=8,hidden_size=8,
                intermediate_size=16,num_hidden_layers=1,num_attention_heads=2,num_labels=3,
                label2id=labels,id2label={v:k for k,v in labels.items()},max_position_embeddings=32,
                attn_implementation="eager"))
            ds=NERDataset([["alpha","beta","betas","alpha","beta"]],
                        [["O","O","B-DISEASE","I-DISEASE","O"]],"fixture-dev")
            manifest={"model_kind":"transformer","evaluation":{"segmentation":"document",
                "windowing":"non-overlapping overflow windows"},"hyperparameters":{"max_length":5,
                "label2id":labels},"splits":{"dev":fingerprint(ds)}}
            index=DocumentWindowIndex(model,tokenizer,ds,manifest)
            protocol=load_protocol()
            reg=registration_fixture("transformer",41,{"fixture":True},root/"synthetic-model")
            predictions=index.predictions(batch_size=2)
            plan=driver.build_plan(reg,"dev",ds,predictions,protocol)
            self.assertTrue(any(t["word_idx"]==2 for t in plan["targets"]))
            report=driver.run_phase(root/"dev",plan,lambda t:index.target(t["document_idx"],t["word_idx"],
                expected_label=t["target_label"]),protocol)
            self.assertTrue(report["complete"],report)
            rows,_=driver.collect_attempts(root/"dev",plan)
            boundary=[r for r in rows if r["word_idx"]==2]
            self.assertEqual(len(boundary),5)
            self.assertTrue(all(r["alignment"]["partial_word_indices"]==[2] for r in boundary))
            self.assertTrue(all(r["word_positions"]==[0,1,2] for r in boundary))
            self.assertLess(next(r for r in boundary if r["method"]=="ig")["diagnostics"]["ig_absolute_residual"],1e-4)
