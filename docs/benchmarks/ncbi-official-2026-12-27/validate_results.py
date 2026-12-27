"""Validate complete frozen official NER experiment and return aggregate JSON only.
This does not rerun inference or alter model selection. No paths or raw labels
are included in the exported public summary.
"""
from __future__ import annotations
import argparse, hashlib, json, math, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'repo' / 'code'))
from data_loader import load_iob
from Evaluation import evaluate
from run_artifacts import fingerprint, validate_manifest


def load(p): return json.loads(p.read_text())
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_metrics(gold, pred, metrics):
    assert len(gold) == len(pred) == 100
    assert sum(map(len, gold)) == sum(map(len, pred)) == 24495
    assert sum(tag == 'B-DISEASE' for row in gold for tag in row) == 960
    assert all(len(a)==len(b) and set(b) <= {'O','B-DISEASE','I-DISEASE'} for a,b in zip(gold,pred))
    record=evaluate(gold,pred,print_report=False)
    for key in ('precision','recall','f1'):
        assert math.isclose(record[key],metrics[key],rel_tol=0,abs_tol=1e-12),(key,record[key],metrics[key])
    return {key:float(record[key]) for key in ('precision','recall','f1')}


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--out',type=Path);args=parser.parse_args()
    plan=load(ROOT/'artifacts/frozen-plan.json')
    assert digest(ROOT/'artifacts/frozen-plan.json')=='b701c45db20a851063aca22f999acbd88f9052d8a0031097e1b52d60eb393db6'
    expected={s:fingerprint(load_iob(str(ROOT/'official'/f'{s}.iob'),segment='document')) for s in ('train','dev','test')}
    for split in expected: assert digest(ROOT/'official'/f'{split}.iob')==plan['corpus']['splits'][split]['bio_sha256']
    gold=load_iob(str(ROOT/'official/test.iob'),segment='document').tags
    nb=load(ROOT/'artifacts/nb.json'); rows=[json.loads(line) for line in (ROOT/'artifacts/nb-predictions.jsonl').read_text().splitlines()]
    assert [r['sequence_index'] for r in rows]==list(range(100)) and [r['gold'] for r in rows]==gold
    assert nb['code_commit']==plan['source_commit'] and nb['segment']=='document' and nb['deterministic'] is True
    assert nb['test_tokens']==nb['predicted_tokens']==24495 and nb['test_sequences']==100
    for s in ('train','test'): assert nb['data_sha256'][s]==plan['corpus']['splits'][s]['bio_sha256']
    result={'frozen_plan_sha256':digest(ROOT/'artifacts/frozen-plan.json'),'source_commit':plan['source_commit'],'source_tree':plan['source_tree'],'protocol':plan,'official_normalized_split_sha256':{k:v['sha256'] for k,v in expected.items()},'source_model_file_hashes':load(ROOT/'artifacts/pretrained-files.json'),'safetensors_conversion':load(ROOT/'artifacts/safetensors-conversion.json'),'tokenizer_coverage':load(ROOT/'artifacts/transformer-coverage-preflight.json'),'models':{}}
    result['models']['naive_bayes']={'n_runs':1,'deterministic':True,'metrics':verify_metrics(gold,[r['predicted'] for r in rows],nb),'test_documents':100,'test_tokens':24495,'gold_mentions':960,'runtime_seconds':nb['runtime_seconds'],'artifact_sha256':{'metrics':digest(ROOT/'artifacts/nb.json'),'predictions':digest(ROOT/'artifacts/nb-predictions.jsonl')},'software':nb['dependencies']}
    for kind in ('bilstm','bilstm_crf','transformer'):
        runs=[]
        for seed in plan['seeds']:
            manifests=list((ROOT/'artifacts/bundles').glob(f'{kind}-seed{seed}-*/manifest.json'))
            assert len(manifests)==1,(kind,seed,len(manifests)); path=manifests[0]
            m=validate_manifest(path.parent,expected_model_kind=kind,expected_dataset='ncbi'); assert m['seed']==seed
            assert m['code']['commit']==plan['source_commit'] and m['code']['working_tree_dirty'] is False
            for s in expected:
                for key in ('sha256','sequences','tokens'): assert m['splits'][s][key]==expected[s][key],(kind,seed,s,key)
            assert m['evaluation']['segmentation']=='document'
            hp=m['hyperparameters']; configured=plan['transformer'] if kind=='transformer' else plan['recurrent']; assert all(hp[k]==v for k,v in configured.items()),(kind,seed,'config mismatch')
            if kind=='transformer': assert hp['requested_revision']==plan['model_source']['revision']
            metrics=load(path.parent/'metrics.json'); predictions=load(path.parent/'predictions.json'); assert predictions['y_true']==gold
            assert metrics['test_tokens']==metrics['predicted_tokens']==24495
            sanitized={k:v for k,v in hp.items() if k!='pretrained_model'}
            if kind=='transformer': sanitized['pretrained_model']=plan['model_source']['id']; sanitized['pretrained_checkpoint_load']='verified local safetensors conversion; source revision pinned separately'
            runs.append({'seed':seed,'metrics':verify_metrics(gold,predictions['y_pred'],metrics),'test_documents':100,'test_tokens':24495,'gold_mentions':960,'runtime_seconds':metrics['elapsed_seconds'],'hyperparameters':sanitized,'evaluation':m['evaluation'],'software':m['software'],'manifest_sha256':digest(path),'artifact_sha256':m['artifacts']})
        result['models'][kind]={'n_runs':len(runs),'seeds':plan['seeds'],'runs':runs,'mean':{key:statistics.fmean(r['metrics'][key] for r in runs) for key in ('precision','recall','f1')},'population_std':{key:statistics.pstdev(r['metrics'][key] for r in runs) for key in ('precision','recall','f1')}}
    assert sum(x['n_runs'] for x in result['models'].values())==10
    text=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.out:
        with args.out.open('x') as out:out.write(text)
    else:print(text)

if __name__=='__main__':main()
