"""Compare the completed four cells on the same original evaluation states."""
from collections import defaultdict
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pyarrow.parquet as pq

ops=Path('/home/buh/rose-paper-dec10/ops')
sys.path.insert(0,str(ops))
from trace_ce import verify_identity
out=Path('/grogu/user/buh/outputs/rose-paper-dec10')
v=out/'inspection-20261212T1200'
old=ops/'inspection-dec12-1200/libero1000-reference'
read=lambda f: json.loads(f.read_text())
def sha(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
hist=old/'outputs/libero1000_20261111'
fixed=read(ops/'official_eval_identity.json')
state_to_id={(e['task_id'],e['init_state_sha256']):int(i) for i,e in fixed['episodes'].items()}
assert len(state_to_id)==100
selected=read(hist/'split_audit.json')['selected50']
states=defaultdict(list)
for file in sorted((old/'data/libero1000_20261111/eval/meta/episodes').rglob('*.parquet')):
    assert sha(file)==read(old/'files.json')[str(file.relative_to(old))]
    for row in pq.read_table(file,columns=['episode_index','libero/task_id','libero/init_state']).to_pylist():
        if row['episode_index'] not in selected: continue
        task=row['libero/task_id']
        digest=hashlib.sha256(np.asarray(row['libero/init_state'],dtype='<f8').tobytes()).hexdigest()
        states[task].append((row['episode_index'],state_to_id[task,digest]))
assert all(len(v)==5 for v in states.values()) and len(states)==10
def historical(report,weight):
    assert report['sha256']==weight and report['eval_batch_size']==5 and not report['smoke']
    results={}
    for t in report['per_task']:
        task=t['task']; ordered=sorted(states[task])
        assert t['policy_seed']==1000+task%4*50+task//4*5
        for i,e in enumerate(t['per_episode']):
            assert e['episode_ix']==i and e['seed']==100000+5*task+i
            results[ordered[i][1]]=bool(e['success'])
    assert len(results)==50
    return results
def paper(report):
    verify_identity(report,fixed['primary'],fixed)
    return {e['mam_episode_index']:bool(e['success']) for e in report['per_episode']}

from statistics import mean
v=out/'inspection-20261216T0900'
history=read(Path(__file__).with_name('history-rounds.json'))
answer={}
for method,rounds in history.items():
    paper_reports={r['step']:r['metrics'] for r in map(json.loads,(out/method/'logs/eval_metrics.jsonl').read_text().splitlines())}
    evidence={}
    for s,rec in rounds.items():
        step=int(s)
        if step not in paper_reports:
            assert sys.argv[1]=='opening' and step>max(paper_reports)
            continue
        hist_hits=historical(dict(sha256=rec['model_sha'],per_task=rec['tasks'],eval_batch_size=5,smoke=False),rec['model_sha'])
        current_hits=paper(paper_reports[step])
        assert set(hist_hits)==set(current_hits)==set(fixed['primary'])
        evidence[step]={k:2*sum(vals.values()) for k,vals in [('500',current_hits),('1000',hist_hits)]}
        evidence[step]['both']=sum(current_hits[i] and hist_hits[i] for i in current_hits)
        evidence[step]['input_report_sha256']=rec['report_sha']
    top={}
    for k in ('500','1000'):
        steps=sorted(evidence,key=lambda s:(-evidence[s][k],s))[:3]
        top[k]=dict(steps=steps,sr_pct={cohort:mean(evidence[s][cohort] for s in steps) for cohort in ('500','1000')})
    answer[method]=dict(grid=evidence,top3=top)
(v/('libero-history-'+sys.argv[1]+'.json')).write_text(json.dumps(answer,indent=2,allow_nan=False))
