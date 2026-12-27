"""Frozen official benchmark executor. Completed jobs are verified and reused."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(REPO/'code'))
from data_loader import load_iob
from run_artifacts import validate_manifest


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def verify(job,metrics_path):
    from seqeval.metrics import precision_score,recall_score,f1_score
    from seqeval.scheme import Entities,IOB2
    metrics=json.loads(metrics_path.read_text())
    gold=load_iob(ROOT/'data/test.iob',segment='document').tags
    if job['model']=='naive_bayes':
        rows=[json.loads(line) for line in (metrics_path.parent/'predictions.jsonl').read_text().splitlines()]
        actual_gold=[r['gold'] for r in rows];pred=[r['predicted'] for r in rows]
    else:
        bundle=validate_manifest(metrics['run_dir'],'transformer' if job['model']=='pubmedbert' else job['model'],'ncbi')
        if bundle['code']['commit'] != PLAN['code_commit'] or bundle['code']['working_tree_dirty']:
            raise ValueError('Run source differs from the clean frozen commit')
        stored=json.loads((Path(metrics['run_dir'])/'predictions.json').read_text())
        actual_gold=stored['y_true'];pred=stored['y_pred']
    if actual_gold!=gold or len(pred)!=100 or any(len(a)!=len(b) for a,b in zip(gold,pred)):
        raise ValueError('Held-out predictions do not match all 100 original abstracts')
    if sum(map(len,pred))!=24495 or metrics['test_tokens']!=24495 or metrics['predicted_tokens']!=24495:
        raise ValueError('Incomplete held-out token coverage')
    for key,fn in [('precision',precision_score),('recall',recall_score),('f1',f1_score)]:
        value=float(fn(gold,pred,mode='strict',scheme=IOB2,zero_division=0))
        if abs(value-metrics[key])>1e-12:raise ValueError('Stored and recomputed entity metrics disagree')
    gs=set(e for row in Entities(gold,IOB2).entities for e in row)
    ps=set(e for row in Entities(pred,IOB2).entities for e in row)
    if len(gs)!=960:raise ValueError('Unexpected gold entity count')
    return {'metrics_path':str(metrics_path),'metrics_sha256':sha(metrics_path),
            'precision':metrics['precision'],'recall':metrics['recall'],'f1':metrics['f1'],
            'test_abstracts':100,'test_tokens':24495,'gold_entities':len(gs),
            'predicted_entities':len(ps),'true_positive_entities':len(gs&ps),
            'false_positive_entities':len(ps-gs),'false_negative_entities':len(gs-ps)}


def run_job(job):
    folder=ROOT/'jobs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
    with (folder/'job.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status_path=folder/'status.json'
        if status_path.exists():
            prior=json.loads(status_path.read_text())
            if prior.get('status')=='complete':
                verified=verify(job,Path(prior['metrics_path']))
                if verified['metrics_sha256']!=prior['metrics_sha256']:raise ValueError('Completed metrics changed')
                print('REUSED',job['id'],flush=True)
                return prior
        attempt=folder/f'attempt-{len(list(folder.glob("attempt-*")))+1}'
        attempt.mkdir()
        argv=[str(REPO/job['python']),str(REPO/job['script']),*job['args']]
        if job['model']=='naive_bayes':
            metrics_path=attempt/'metrics.json'
            argv += ['--out',str(metrics_path),'--predictions-out',str(attempt/'predictions.jsonl')]
        elif job['model']=='pubmedbert':
            local=json.loads((ROOT/'pretrained-local.json').read_text())
            if local['revision']!=PLAN['pretrained_model']['sha']:raise ValueError('Model revision mismatch')
            for name,digest in local['files'].items():
                if sha(Path(local['snapshot'])/name)!=digest:raise ValueError('Pretrained bytes changed')
            argv += ['--model',local['snapshot'],'--revision',local['revision'],'--output-dir',str(attempt/'runs')]
            metrics_path=None
        else:
            metrics_path=attempt/'metrics.json'
            argv += ['--save-dir',str(attempt/'runs'),'--out',str(metrics_path)]
        state={'job':job,'status':'running','attempt':str(attempt),
               'command':argv,'started_utc':datetime.now(timezone.utc).isoformat()}
        write(status_path,state)
        env=dict(os.environ,TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTRAOP_THREADS='2',
                 TF_NUM_INTEROP_THREADS='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                 HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                 TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
        start=time.monotonic()
        print('STARTED',job['id'],flush=True)
        try:
            with (attempt/'execution.log').open('w') as log:
                proc=subprocess.Popen(argv,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
                state['pid']=proc.pid;write(status_path,state)
                code=proc.wait()
            if code:raise RuntimeError(f'Command exited {code}; see {attempt}/execution.log')
            if metrics_path is None:
                found=list((attempt/'runs').glob('*/metrics.json'))
                if len(found)!=1:raise ValueError('Expected exactly one completed transformer bundle')
                metrics_path=found[0]
            state.update(verify(job,metrics_path))
            state.update(status='complete',wall_seconds=time.monotonic()-start,
                         finished_utc=datetime.now(timezone.utc).isoformat())
            if job['model']=='pubmedbert':
                trainer=Path(json.loads(metrics_path.read_text())['run_dir'])/'trainer'
                # Only this successful job's unbound intermediate checkpoints.
                if trainer.is_dir():shutil.rmtree(trainer)
                state['trainer_intermediates_removed']=True
            write(status_path,state)
            print('COMPLETED',job['id'],'coverage verified',flush=True)
            return state
        except BaseException as exc:
            state.update(status='failed',error=f'{type(exc).__name__}: {exc}',wall_seconds=time.monotonic()-start)
            write(status_path,state)
            print('FAILED',job['id'],state['error'],flush=True)
            raise


PLAN=json.loads((ROOT/'freeze.json').read_text())
if subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()!=PLAN['code_commit']:
    raise SystemExit('Frozen commit mismatch')
if subprocess.check_output(['git','status','--porcelain'],cwd=REPO,text=True).strip():
    raise SystemExit('Working tree is dirty')
for split,expected in PLAN['data_sha256'].items():
    if sha(ROOT/f'data/{split}.iob')!=expected:raise SystemExit('Frozen dataset mismatch')
phase=sys.argv[1] if len(sys.argv)>1 else 'all'
jobs=[j for j in PLAN['jobs'] if phase=='all' or j['phase']==phase]
if not jobs:raise SystemExit('Unknown or empty phase')
if phase=='recurrent':
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run_job,jobs))
else:
    for job in jobs:run_job(job)
