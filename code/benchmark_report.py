"""Validate frozen official NCBI executions; never average away a missing seed."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import statistics

from data_loader import load_iob
from run_artifacts import validate_manifest, split_fingerprints

SEEDS = (41,42,43)
MODELS = ('naive_bayes','bilstm','bilstm_crf','pubmedbert')
METRICS = ('precision','recall','f1')


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()


def entity_metrics(gold,pred):
    from seqeval.metrics import precision_score,recall_score,f1_score
    from seqeval.scheme import Entities,IOB2
    if not gold or len(gold)!=len(pred) or any(len(a)!=len(b) for a,b in zip(gold,pred)):
        raise ValueError('Missing or misaligned predicted sequences')
    if any(t not in {'O','B-DISEASE','I-DISEASE'} for seq in pred for t in seq):
        raise ValueError('Unexpected predicted entity label')
    gs={e for row in Entities(gold,IOB2).entities for e in row}
    ps={e for row in Entities(pred,IOB2).entities for e in row}
    result={name:float(fn(gold,pred,mode='strict',scheme=IOB2,zero_division=0))
            for name,fn in zip(METRICS,(precision_score,recall_score,f1_score))}
    return {**result,'test_abstracts':len(gold),'test_tokens':sum(map(len,gold)),
            'gold_entities':len(gs),'predicted_entities':len(ps),
            'true_positive_entities':len(gs&ps),'false_positive_entities':len(ps-gs),
            'false_negative_entities':len(gs-ps)}


def aggregate(rows):
    """Only complete model groups get means/stds; partial observations stay separate."""
    if any(row['model'] not in MODELS for row in rows):
        raise ValueError('Unknown model in benchmark observations')
    result=[]
    for model in MODELS:
        found=[row for row in rows if row['model']==model]
        required=[None] if model=='naive_bayes' else list(SEEDS)
        seeds=[row.get('seed') for row in found]
        if len(set(seeds))!=len(seeds) or set(seeds)-set(required):
            raise ValueError('Unexpected or duplicated model seed')
        complete=sorted(seeds,key=str)==sorted(required,key=str)
        row={'model':model,'complete':complete,'expected_runs':len(required),
             'verified_runs':len(found),'missing_seeds':[s for s in required if s not in seeds]}
        for metric in METRICS:
            values=[r[metric] for r in found]
            row[metric+'_mean']=statistics.fmean(values) if complete else None
            row[metric+'_std_population']=statistics.pstdev(values) if complete else None
        result.append(row)
    return result


def verified_metrics_path(status):
    path=Path(status['metrics_path'])
    if digest(path)!=status['metrics_sha256']:
        raise ValueError('Completed metrics file changed')
    return path


def verify_splits(actual,expected):
    if set(actual)!=set(expected):
        raise ValueError('Run split inventory differs from the frozen corpus')
    for split,reference in expected.items():
        if any(actual[split].get(key)!=reference[key] for key in ('sha256','sequences','tokens')):
            raise ValueError(f'Run {split} fingerprint differs from the frozen corpus')


def collect(root):
    root=Path(root).resolve()
    freeze=json.loads((root/'freeze.json').read_text())
    expected=json.loads((Path(__file__).resolve().parents[1]/'docs/ncbi-official-preflight.json').read_text())
    if freeze['std_convention']!='population (ddof=0)' or freeze['seeds']!=list(SEEDS):
        raise ValueError('Unexpected frozen statistical protocol')
    for split,info in expected['splits'].items():
        if (freeze['data_sha256'][split]!=info['bio_sha256']
                or digest(root/f'data/{split}.iob')!=info['bio_sha256']
                or digest(root/'archives'/info['source'])!=info['source_sha256']):
            raise ValueError('Official source/derived corpus differs from frozen input')
    if digest(root/'execute.py')!=freeze['executor_sha256']:
        raise ValueError('Frozen executor changed')
    for env,sha in freeze['lock_sha256'].items():
        if digest(root/f'{env}-installed.txt')!=sha:
            raise ValueError('Frozen dependency lock changed')
    inputs={split:load_iob(root/f'data/{split}.iob',segment='document')
            for split in ('train','dev','test')}
    references=split_fingerprints(**inputs)
    gold=inputs['test'].tags
    gold_stats=entity_metrics(gold,gold)
    if tuple(gold_stats[k] for k in ('test_abstracts','test_tokens','gold_entities'))!=(100,24495,960):
        raise ValueError('Unexpected official test corpus shape')
    rows,statuses=[],[]
    plan=freeze['jobs']
    identities=[(job['model'],job.get('seed')) for job in plan]
    required=[('naive_bayes',None)]+[(m,s) for m in MODELS[1:] for s in SEEDS]
    if sorted(identities,key=str)!=sorted(required,key=str):
        raise ValueError('Frozen job inventory is incomplete or duplicated')
    for job in plan:
        state_path=root/'jobs'/job['id']/'status.json'
        if not state_path.exists():
            statuses.append({'job':job['id'],'status':'not_started'})
            continue
        state=json.loads(state_path.read_text())
        if state['job']!=job:
            raise ValueError('Executed job differs from frozen command')
        attempts=list(state_path.parent.glob('attempt-*'))
        failed=[]
        for attempt in attempts:
            record=attempt/'failed-status.json'
            if record.exists():
                item=json.loads(record.read_text())
                failed.append({'attempt':attempt.name,'error':item['error'],
                               'record_sha256':digest(record)})
        statuses.append({'job':job['id'],'status':state['status'],'error':state.get('error'),
                         'attempt_count':len(attempts),'prior_failed_attempts':failed})
        if state['status']!='complete':
            continue
        path=verified_metrics_path(state);metrics=json.loads(path.read_text())
        selection={}
        if job['model']=='naive_bayes':
            stored=[json.loads(line) for line in (path.parent/'predictions.jsonl').read_text().splitlines()]
            actual_gold=[r['gold'] for r in stored];pred=[r['predicted'] for r in stored]
            if any(metrics['data_sha256'][s]!=freeze['data_sha256'][s] for s in ('train','test')):
                raise ValueError('Baseline training/test bytes differ from frozen corpus')
            if metrics['code_commit']!=freeze['code_commit'] or metrics['segment']!='document':
                raise ValueError('Baseline source/segmentation mismatch')
        else:
            manifest=validate_manifest(metrics['run_dir'],
                'transformer' if job['model']=='pubmedbert' else job['model'],'ncbi')
            verify_splits(manifest['splits'],references)
            if (manifest['code']['commit']!=freeze['code_commit']
                    or manifest['code']['working_tree_dirty'] or manifest['seed']!=job['seed']
                    or manifest['evaluation']['selection']!='minimum official dev loss'
                    or manifest['evaluation']['segmentation']!='document'):
                raise ValueError('Run source, seed or development-selection protocol mismatch')
            selection={key:manifest['evaluation'].get(key) for key in
                       ('selection','selected_epoch','best_checkpoint','best_dev_loss')}
            stored=json.loads((Path(metrics['run_dir'])/'predictions.json').read_text())
            actual_gold,pred=stored['y_true'],stored['y_pred']
            if job['model']=='pubmedbert':
                if manifest['hyperparameters']['requested_revision']!=freeze['pretrained_model']['sha']:
                    raise ValueError('Unpinned transformer revision')
        if actual_gold!=gold:
            raise ValueError('Run gold labels differ from the official held-out split')
        recalculated=entity_metrics(gold,pred)
        if (metrics['test_tokens']!=24495 or metrics['predicted_tokens']!=24495
                or any(abs(metrics[k]-recalculated[k])>1e-12 for k in METRICS)):
            raise ValueError('Stored metrics/coverage disagree with recomputed predictions')
        rows.append({'job':job['id'],'model':job['model'],'seed':job.get('seed'),
                     **recalculated,'wall_seconds':state['wall_seconds'],
                     'metrics_sha256':state['metrics_sha256'],'selection':selection})
    summary=aggregate(rows)
    return {'schema_version':1,'observed_utc':datetime.now(timezone.utc).isoformat(),'status':'complete' if all(r['complete'] for r in summary) else 'incomplete',
            'freeze_sha256':digest(root/'freeze.json'),'code_commit':freeze['code_commit'],
            'executor_sha256':freeze['executor_sha256'],'reporter_sha256':digest(__file__),
            'std_convention':freeze['std_convention'],
            'data_sha256':freeze['data_sha256'],'hardware':freeze['hardware'],
            'pretrained_model':{k:freeze['pretrained_model'][k] for k in ('id','sha','license')},
            'expected_runs':10,'verified_runs':len(rows),'jobs':statuses,
            'per_run':rows,'models':summary,
            'pipeline':json.loads((root/'pipeline.json').read_text()) if (root/'pipeline.json').exists() else None}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True,help='New report path; refuses overwrite')
    args=p.parse_args(argv)
    report=collect(args.root)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False);out.write('\n')
    print(f"{report['verified_runs']}/10 verified runs; {report['status']}")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
