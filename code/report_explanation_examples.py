"""Sanitized post-run NCBI explanation report with strict attempt coverage.

Input is one local frozen target plan and attempt JSONL for one checkpoint and
split. This tool performs no model execution; see docs/explanation-error-analysis.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import combinations
import re
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from explainers.quality_controls import attribution_agreement, seed_stability, summarize_metric_rows

BUCKETS = ("exact_match", "missed_mention", "boundary_error", "false_positive", "matched_negative")
TAGS = {"O", "B-DISEASE", "I-DISEASE"}
LIME_SEEDS = (41,42,43)
RANDOM_SEEDS = (41,42,43)


def expected_methods(model_kind):
    if model_kind not in {"bilstm","bilstm_crf","transformer"}:
        raise ValueError("unsupported model kind")
    return [("lime",seed) for seed in LIME_SEEDS] + [("ig",42)] + (
        [("attention",42)] if model_kind=="transformer" else [])


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _identity(value):
    return _digest(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,
                              allow_nan=False).encode("utf-8"))


def verify_completion(plan, attempts, completion, attempt_sha256):
    """Independently verify the driver's immutable receipt and record identities.

    This is transport/integrity validation, not proof of correct model training.
    Completed receipts with failures may be inspected but cannot yield a passed
    report. Incomplete/missing attempt inventory is rejected by validation.
    """
    plan_id=_identity(plan)
    expected=len(plan["targets"])*len(expected_methods(plan["model_kind"]))
    scored=sum(a["status"]=="scored" for a in attempts)
    if plan.get("origin") not in {"original","retrained_frozen_protocol"}:
        raise ValueError("unsupported checkpoint origin")
    if not isinstance(plan.get("config_id"),str) or not re.fullmatch(r"[0-9a-f]{64}",plan["config_id"]):
        raise ValueError("missing frozen engine config id")
    checks={"plan_id":plan_id,"checkpoint_id":plan["checkpoint_id"],"origin":plan["origin"],
            "split":plan["split"],"expected_attempts":expected,"attempted":len(attempts),
            "scored":scored,"failed":len(attempts)-scored,"missing":expected-len(attempts),
            "complete":bool(expected and scored==expected),"attempts_sha256":attempt_sha256}
    if any(completion.get(k)!=v for k,v in checks.items()):
        raise ValueError("completion receipt does not match exact plan/attempt bytes and counts")
    target_frames={}
    for a in attempts:
        expected_id=_identity([a["target_id"],a["method"],a["seed"]])
        binding={"plan_id":plan_id,"config_id":plan["config_id"],"origin":plan["origin"],
                 "checkpoint_id":plan["checkpoint_id"],"attempt_id":expected_id,
                 "dataset":"ncbi","baseline":"UNK"}
        if any(a.get(k)!=v for k,v in binding.items()):
            raise ValueError("attempt binding differs from frozen plan")
        if a.get("record_sha256")!=_identity({k:v for k,v in a.items() if k!="record_sha256"}):
            raise ValueError("attempt record digest mismatch")
        if a["status"]=="scored":
            frame={k:a[k] for k in ("word_positions","target_local_idx","alignment","target_label_id")}
            prob=(a["original_probability"],a["baseline_probability"])
            if any(not _number(x) or not 0<=x<=1 for x in prob):
                raise ValueError("invalid attempt probability endpoints")
            old_frame,old_prob=target_frames.setdefault(a["target_id"],(frame,prob))
            if old_frame!=frame or any(not math.isclose(x,y,abs_tol=1e-6) for x,y in zip(prob,old_prob)):
                raise ValueError("exact driver target alignment/endpoints differ")


def _number(x):
    return type(x) in (float,int) and math.isfinite(x)


def _vector(v,n=None,probabilities=False):
    if not isinstance(v,list) or not v or (n is not None and len(v)!=n) or any(not _number(x) for x in v):
        raise ValueError("invalid or misaligned finite vector")
    if probabilities and any(not 0<=x<=1 for x in v):
        raise ValueError("invalid probability curve")
    return v


def _validate_controls(report, n, signed):
    if report["word_count"] != n or report["signed"] is not signed or type(report["ranking_informative"]) is not bool:
        raise ValueError("invalid control identity")
    curves = report["curves"]
    controls = [curves["magnitude"],curves["least"],*curves["random"]]
    if signed:
        controls.append(curves["signed_descending"])
    if [r["seed"] for r in curves["random"]] != list(RANDOM_SEEDS):
        raise ValueError("random controls do not match frozen seed order")
    reference = controls[0]
    for c in controls:
        d = _vector(c["deletion_curve"],n+1,probabilities=True)
        i = _vector(c["insertion_curve"],n+1,probabilities=True)
        if not (math.isclose(d[0],i[-1],abs_tol=1e-6) and math.isclose(d[-1],i[0],abs_tol=1e-6)
                and math.isclose(d[0],reference["original_probability"],abs_tol=1e-6)
                and math.isclose(d[-1],reference["baseline_probability"],abs_tol=1e-6)):
            raise ValueError("inconsistent fixed-target endpoints")
        area = lambda y: sum((a+b)/2 for a,b in zip(y,y[1:]))/n
        da,ia=area(d),area(i)
        for field,value in (("deletion_auc",da),("insertion_auc",ia),("gap",ia-da),
                            ("original_probability",d[0]),("baseline_probability",d[-1])):
            if not _number(c.get(field)) or not math.isclose(c[field],value,abs_tol=1e-9):
                raise ValueError("curve metric disagrees with reported values")
    random_mean = {key:sum(c[key] for c in curves["random"])/len(RANDOM_SEEDS)
                   for key in ("gap","deletion_auc","insertion_auc")}
    for key,value in random_mean.items():
        if not math.isclose(curves["random_mean"][key],value,abs_tol=1e-9):
            raise ValueError("random mean metric mismatch")
    for label,control in (("random_mean",random_mean),("least",curves["least"])):
        expected = {"gap":reference["gap"]-control["gap"],
                    "deletion_auc":control["deletion_auc"]-reference["deletion_auc"],
                    "insertion_auc":reference["insertion_auc"]-control["insertion_auc"]}
        if any(not math.isclose(curves[f"advantage_over_{label}"][key],value,abs_tol=1e-9)
               for key,value in expected.items()):
            raise ValueError("control advantage mismatch")


def validate_attempts(plan, attempts):
    """Reject wrong plans, incomplete attempt inventories and alignment drift."""
    if plan["protocol_id"] != "ncbi-official-explainability-v1" or plan["split"] not in {"dev","test"}:
        raise ValueError("unsupported protocol identity")
    kind,seed,split = plan["model_kind"],plan["model_seed"],plan["split"]
    if type(seed) is not int or seed not in (41,42,43):
        raise ValueError("unknown model seed")
    targets={}
    for t in plan["targets"]:
        for key in ("document_idx","word_idx"):
            if type(t[key]) is not int or t[key]<0:
                raise ValueError("invalid target position")
        target_id=t["target_id"]
        membership, selected=t["buckets"],t["selected_for"]
        if (target_id!=f'{split}:{t["document_idx"]}:{t["word_idx"]}' or t["split"]!=split
                or t["target_label"] not in TAGS or t["gold_label"] not in TAGS or
                not selected or len(set(selected))!=len(selected) or len(set(membership))!=len(membership)
                or set(selected)-set(membership) or set(membership)-set(BUCKETS) or target_id in targets):
            raise ValueError("bad or duplicate selected target")
        targets[target_id]=t
    coverage=plan["coverage"]
    count_fields=("documents","tokens","orphan_predicted_i_tokens","unique_targets","negative_match_documents")
    if any(type(coverage.get(k)) is not int or coverage[k]<0 for k in count_fields):
        raise ValueError("invalid coverage count")
    if any(t["document_idx"]>=coverage["documents"] for t in targets.values()):
        raise ValueError("target document outside plan")
    if coverage["unique_targets"]!=len(targets) or set(coverage["selected_counts"])!=set(BUCKETS) or set(coverage["candidate_counts"])!=set(BUCKETS):
        raise ValueError("plan target count mismatch")
    for bucket in BUCKETS:
        n=sum(bucket in t["selected_for"] for t in targets.values())
        if (type(coverage["selected_counts"][bucket]) is not int or type(coverage["candidate_counts"][bucket]) is not int
                or coverage["selected_counts"][bucket]!=n or coverage["candidate_counts"][bucket]<n
                or n > (2 if split=="dev" else 10)):
            raise ValueError("plan selected/candidate bucket mismatch")
    if coverage["empty_buckets"] != [b for b in BUCKETS if coverage["candidate_counts"][b]==0]:
        raise ValueError("empty-bucket accounting mismatch")
    expected_specs=expected_methods(kind)
    if "expected_methods" in plan and plan["expected_methods"] != [list(x) for x in expected_specs]:
        raise ValueError("plan method inventory does not match frozen protocol")
    expected={(tid,m,s) for tid in targets for m,s in expected_specs}
    by_key, positions, endpoints, checkpoint={}, {}, {}, None
    for a in attempts:
        key = (a["target_id"],a["method"],a["seed"])
        if type(a["seed"]) is not int or type(a["model_seed"]) is not int or key not in expected or key in by_key:
            raise ValueError("unexpected or duplicate target/method/explainer seed attempt")
        t=targets[key[0]]
        if (a["model_kind"],a["model_seed"],a["split"],a["target_label"])!=(kind,seed,split,t["target_label"]):
            raise ValueError("attempt does not match frozen target/model identity")
        for field in ("document_idx","word_idx","gold_label","selected_for"):
            if field in a and a[field]!=t[field]:
                raise ValueError(f"attempt {field} differs from frozen plan")
        if "signed" in a and a["signed"] is not (key[1]!="attention"):
            raise ValueError("attempt sign policy differs from method")
        current_checkpoint=a["checkpoint_id"]
        if "checkpoint_id" in plan and plan["checkpoint_id"] != current_checkpoint:
            raise ValueError("attempt checkpoint differs from plan")
        if not isinstance(current_checkpoint,str) or not re.fullmatch(r"[0-9a-f]{64}",current_checkpoint):
            raise ValueError("checkpoint identity must be a SHA256 digest")
        if checkpoint is None:
            checkpoint=current_checkpoint
        if current_checkpoint!=checkpoint:
            raise ValueError("mixed checkpoint identities")
        status=a["status"]
        if status not in {"scored","failed","undefined"}:
            raise ValueError("invalid attempt status")
        if status=="scored":
            pos=a["word_positions"]
            idx=a["target_local_idx"]
            if (not isinstance(pos,list) or not pos or any(type(i) is not int or i<0 for i in pos)
                    or pos!=sorted(set(pos)) or type(idx) is not int or not 0<=idx<len(pos)
                    or pos[idx]!=t["word_idx"]):
                raise ValueError("attempt word alignment does not identify fixed target")
            if positions.setdefault(key[0],pos)!=pos:
                raise ValueError("methods use different visible target contexts")
            vector=_vector(a["attributions"],len(pos))
            if key[1]=="attention" and (any(x<0 for x in vector) or sum(vector)>1+1e-5):
                raise ValueError("attention cannot be signed")
            if key[2]==42 and a.get("controls") is None:
                raise ValueError("missing primary method controls")
            if a.get("controls") is not None:
                _validate_controls(a["controls"],len(pos),key[1]!="attention")
                expected_rank=len(vector)>1 and max(map(abs,vector))>min(map(abs,vector))
                if a["controls"]["ranking_informative"] is not expected_rank:
                    raise ValueError("ranking information flag disagrees with attribution vector")
                c=a["controls"]["curves"]["magnitude"]
                pair=(c["original_probability"],c["baseline_probability"])
                if "original_probability" in a and any(not math.isclose(a[k],value,abs_tol=1e-6) for k,value in zip(("original_probability","baseline_probability"),pair)):
                    raise ValueError("record endpoint differs from control curve")
                original=endpoints.setdefault(key[0],pair)
                if any(not math.isclose(x,y,abs_tol=1e-6) for x,y in zip(pair,original)):
                    raise ValueError("method endpoints differ for the same target")
        elif a.get("attributions") is not None or a.get("controls") is not None:
            raise ValueError("failed/undefined attempts cannot contain fabricated results")
        by_key[key]=a
    if set(by_key)!=expected:
        raise ValueError(f"missing {len(expected-set(by_key))} frozen target/method/seed attempts")
    return targets,by_key,checkpoint


def analysis_rows(plan, attempts):
    targets, by_key, checkpoint=validate_attempts(plan,attempts)
    model_kind=plan["model_kind"]
    primary_methods=["lime","ig"] + (["attention"] if model_kind=="transformer" else [])
    rows=[]
    for tid,t in targets.items():
        base={"dataset":"ncbi","split":plan["split"],"checkpoint_id":checkpoint,
              "baseline":"UNK","target_id":tid,"document_id":str(t["document_idx"]),
              "target_label":t["target_label"]}
        def emit(method,metric,value,status):
            for bucket in ["all",*t["selected_for"]]:
                rows.append({**base,"bucket":bucket,"method":method,"metric":metric,
                             "value":value,"status":status})
        for method in primary_methods:
            a=by_key[(tid,method,42)]
            status=a["status"]
            c=a["controls"]["curves"] if status=="scored" else {}
            ranked=status=="scored" and a["controls"]["ranking_informative"]
            for metric in ("deletion_auc","insertion_auc","gap"):
                for control in ("magnitude","least","random_mean","advantage_over_least","advantage_over_random_mean"):
                    # Even with a valid score, arbitrary tie-index ranking is undefined.
                    result_status="scored" if ranked else ("undefined" if status=="scored" else status)
                    emit(method,f"{metric}_{control}",c[control][metric] if ranked else None,result_status)
            if method in {"lime","ig"}:
                diag=a.get("diagnostics") or {}
                names=("surrogate_weighted_r2","surrogate_weighted_rmse") if method=="lime" else ("ig_absolute_residual",)
                for name in names:
                    value=diag.get(name) if status=="scored" else None
                    if value is not None and not _number(value):
                        raise ValueError("nonfinite or invalid local diagnostic")
                    emit(method,name,value,"scored" if value is not None else ("undefined" if status=="scored" else status))
            # Target-only mass is descriptive; not a claim that the target word
            # is the full disease span or that contextual evidence is plausible.
            if status=="scored":
                mass=sum(abs(x) for x in a["attributions"])
                frac=abs(a["attributions"][a["target_local_idx"]])/mass if mass>0 else None
            else:
                frac=None
            emit(method,"target_absolute_mass_fraction",frac,"scored" if frac is not None else ("undefined" if status=="scored" else status))
        for left,right in combinations(primary_methods,2):
            a,b=(by_key[(tid,m,42)] for m in (left,right))
            both=a["status"]==b["status"]=="scored"
            signed="attention" not in (left,right)
            agreement=attribution_agreement(a["attributions"],b["attributions"],signed=signed) if both else {}
            metrics={"method_magnitude_spearman":agreement.get("magnitude_spearman")}
            if signed:
                metrics["method_sign_agreement"]=agreement.get("sign_agreement")
            for k in (3,5,10):
                for name in ["feature_agreement","rank_agreement"]+(["signed_rank_agreement"] if signed else []):
                    metrics[f"method_{name}_k{k}"]=agreement.get("k_values",{}).get(str(k),{}).get(name)
            for metric,value in metrics.items():
                emit(f"{left}_vs_{right}",metric,value,"scored" if value is not None else ("undefined" if both else "failed"))
        lime_repeats={seed:(by_key[(tid,"lime",seed)]["attributions"]
                            if by_key[(tid,"lime",seed)]["status"]=="scored" else None) for seed in LIME_SEEDS}
        stability=seed_stability(lime_repeats,signed=True)
        valid=[p.get("magnitude_spearman") for p in stability["pairs"]]
        if stability["all_seeds_scored"] and all(v is not None for v in valid):
            emit("lime","repeat_magnitude_spearman",sum(valid)/len(valid),"scored")
        else:
            emit("lime","repeat_magnitude_spearman",None,
                 "undefined" if stability["all_seeds_scored"] else "failed")
    return targets,by_key,rows,checkpoint


def select_examples(targets, by_key):
    """Predeclared per-bucket IG primary gap-advantage extremes, no fallback.

    This is illustrative error diagnosis, not a population selection or a
    test-tuning opportunity. Ties use target ID. No underlying target IDs
    will be exported by report writers.
    """
    chosen=[]
    for bucket in BUCKETS:
        candidates=[]
        for tid,t in targets.items():
            if bucket not in t["selected_for"]:
                continue
            attempt=by_key[(tid,"ig",42)]
            if attempt["status"]=="scored" and attempt["controls"]["ranking_informative"]:
                advantage=attempt["controls"]["curves"]["advantage_over_random_mean"]["gap"]
                candidates.append((advantage,tid))
        if candidates:
            ordered=sorted(candidates)
            if len(ordered)==1:
                chosen.append((bucket,"only_eligible",ordered[0][1],len(ordered)))
            else:
                chosen.extend([(bucket,"lowest_ig_gap_advantage",ordered[0][1],len(ordered)),
                               (bucket,"highest_ig_gap_advantage",ordered[-1][1],len(ordered))])
    return chosen


def _color(value, scale, signed):
    fraction=min(1.,abs(value)/scale)
    target=(24,91,165) if value>=0 else (183,44,55)
    if not signed:
        target=(71,39,126)
    return "#"+"".join(f"{round(255+(c-255)*fraction):02x}" for c in target)


def _text(x,y,s,size=13,**kwargs):
    attrs=" ".join(f'{key.replace("_","-")}="{escape(str(v))}"' for key,v in kwargs.items())
    return f'<text x="{x}" y="{y}" font-size="{size}" {attrs}>{escape(s)}</text>'


def figure_svg(methods, example_id, bucket, selection, target_label, source_kind):
    """SVG containing pseudonym position grid and matched perturbation plots."""
    scored={k:v for k,v in methods.items() if v["status"]=="scored"}
    n=len(next(iter(scored.values()))["word_positions"])
    local_idx=next(iter(scored.values()))["target_local_idx"]
    signed_max=max([abs(v) for m,r in scored.items() if m!="attention" for v in r["attributions"]]+[1e-12])
    width=1000
    top=95
    height=top+len(methods)*35+100+len(scored)*190
    p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" font-family="Arial,sans-serif">',
       '<rect width="100%" height="100%" fill="white"/>',
       _text(24,30,f'{source_kind} | {example_id}',20,font_weight="bold"),
       _text(24,52,f'{bucket} • {selection.replace("_"," ")} | fixed label {target_label} at W{local_idx+1}',14),
       _text(24,73,"Red: negative • Blue: positive (shared symmetric scale) • Purple: unsigned attention",12)]
    x0=116; cell=850/n
    for i,(name,a) in enumerate(methods.items()):
        y=top+i*35
        p.append(_text(24,y+17,name,14,font_weight="bold"))
        if a["status"]!="scored":
            p.append(_text(x0,y+17,"Unavailable ("+a["status"]+")"))
            continue
        for index,value in enumerate(a["attributions"]):
            x=x0+index*cell
            color=_color(value,1. if name=="attention" else signed_max,name!="attention")
            stroke=' stroke="#111827" stroke-width="2"' if index==local_idx else ''
            p.append(f'<rect x="{x:.3f}" y="{y}" width="{cell:.3f}" height="24" fill="{color}"{stroke}><title>W{index+1}: {value:.6g}</title></rect>')
    y=top+len(methods)*35
    for index in sorted({0,local_idx,n-1,*range(9,n,10)}):
        p.append(_text(x0+(index+.5)*cell,y+4,f'W{index+1}',10,text_anchor="middle"))
    p.append(_text(24,y+29,f'Signed scale ±{signed_max:.4g}; attention 0–1; raw word text omitted. Black outline = fixed target.',12))
    p.append(_text(24,y+52,"Matched curves: solid primary magnitude | dashed least | dotted mean of three random rankings",12))
    p.append(_text(24,y+70,"Fixed label probability; horizontal axis = perturbed/restored fraction from 0 to 1",12))
    for index,(method,a) in enumerate(scored.items()):
        cy=y+85+index*190
        c=a["controls"]["curves"]
        p.append(_text(24,cy+14,method,14,font_weight="bold"))
        for column,kind in enumerate(("deletion","insertion")):
            x=65+column*500; py=cy+35; pw=400; ph=120
            p.append(_text(x,py-5,kind.title()+" probability",12))
            p.append(f'<rect x="{x}" y="{py}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#d1d5db"/>')
            for f in (0.,.5,1.):
                p.append(_text(x-8,py+ph*(1-f)+4,f'{f:g}',10,text_anchor="end"))
                p.append(_text(x+pw*f,py+ph+13,f'{f:g}',10,text_anchor="middle"))
            key=kind+"_curve"
            curves={"primary":c["magnitude"][key],"least":c["least"][key],
                    "random":[sum(vals)/len(RANDOM_SEEDS) for vals in zip(*(r[key] for r in c["random"]))]}
            for label,vals in curves.items():
                dash={"primary":"","least":' stroke-dasharray="7 5"',"random":' stroke-dasharray="2 4"'}[label]
                color={"primary":"#175ca8","least":"#a63c40","random":"#65717c"}[label]
                points=" ".join(f'{x+pw*j/n:.3f},{py+ph*(1-v):.3f}' for j,v in enumerate(vals))
                p.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"{dash}/>')
    p.append('</svg>')
    return "\n".join(p)


def run_report(plan,attempts,output,*,source_kind, plan_sha256, attempt_sha256,
               completion=None, completion_sha256=None):
    if source_kind not in ("SYNTHETIC FIXTURE","LOCAL EXPERIMENT (provenance review required)"):
        raise ValueError("explicit source label required")
    if source_kind.startswith("LOCAL EXPERIMENT") and completion is None:
        raise ValueError("local experiment mode requires the driver's completion receipt")
    if completion is not None:
        verify_completion(plan,attempts,completion,attempt_sha256)
    targets,by_key,rows,checkpoint=analysis_rows(plan,attempts)
    summary=summarize_metric_rows(rows) if rows else {"summaries":[],"paired_contrasts":[]}
    # The source table contains local target/document IDs; summary only contains aggregates.
    coverage={}
    for method,seed in expected_methods(plan["model_kind"]):
        label=f'{method}-explainer-{seed}' if method=='lime' else f'{method}-deterministic'
        coverage[label]={status:sum(a["status"]==status for (tid,m,s),a in by_key.items() if (m,s)==(method,seed))
                         for status in ("scored","failed","undefined")}
    output.mkdir(parents=True,exist_ok=False)
    selected=[]
    for idx,(bucket,selection,tid,candidates) in enumerate(select_examples(targets,by_key),1):
        example_id=f'example-{idx:03d}'
        methods={m:by_key[(tid,m,42)] for m in
                 ["lime","ig"]+(["attention"] if plan["model_kind"]=="transformer" else [])}
        filename=example_id+".svg"
        (output/filename).write_text(figure_svg(methods,example_id,bucket,selection,
                                               targets[tid]["target_label"],source_kind),encoding="utf-8")
        selected.append({"example":example_id,"bucket":bucket,"selection":selection,"valid_candidates":candidates,
                         "figure":filename})
    # Do not export target/document IDs, raw text, paths or model weights.
    report={"source_kind":source_kind,"protocol_id":plan["protocol_id"],"split":plan["split"],
            "model_kind":plan["model_kind"],"model_seed":plan["model_seed"],
            "checkpoint_id":checkpoint,"plan_sha256":plan_sha256,"attempt_sha256":attempt_sha256,
            "origin":plan.get("origin") if completion is not None else None,
            "completion_sha256":completion_sha256,"completion_verified":completion is not None,
            "plan_coverage":{k:plan["coverage"][k] for k in ("documents","tokens","orphan_predicted_i_tokens",
                             "candidate_counts","selected_counts","unique_targets","negative_match_documents","empty_buckets")},"attempt_counts":coverage,"examples":selected,
            "all_attempts_scored":all(a["status"]=="scored" for a in by_key.values()) and bool(by_key),
            "claim_scope":"explanation diagnostics, not recognition F1 or clinical utility",
            "limitations":["bucket samples overlap; use selected_for, not general populations",
                           "no source text or target/document IDs exported; no clinical interpretation",
                           "length/OOV/context buckets not in current frozen v1 plan; no post-hoc strata",
                           "confidence intervals exploratory, complete-case, unadjusted",
                           "not an independent checkpoint/provenance verification"], **summary}
    with (output/"report.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    records=report["summaries"]
    if records:
        with (output/"metric-summary.csv").open("x",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in records for k in row)))
            writer.writeheader();writer.writerows(records)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--attempts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--completion",type=Path,help="driver completion.json; required for a local experiment")
    p.add_argument("--source-kind",choices=("SYNTHETIC FIXTURE","LOCAL EXPERIMENT (provenance review required)"),required=True)
    args=p.parse_args(argv)
    plan,attempts=args.plan.read_bytes(),args.attempts.read_bytes()
    completion_raw=args.completion.read_bytes() if args.completion else None
    report=run_report(json.loads(plan),[json.loads(line) for line in attempts.splitlines() if line.strip()],args.out,
                      source_kind=args.source_kind,plan_sha256=_digest(plan),attempt_sha256=_digest(attempts),
                      completion=json.loads(completion_raw) if completion_raw is not None else None,
                      completion_sha256=_digest(completion_raw) if completion_raw is not None else None)
    print(f"{report['source_kind']}: {len(report['examples'])} sanitized example figures")
    return 0 if report["all_attempts_scored"] else 2


if __name__=="__main__":
    raise SystemExit(main())
