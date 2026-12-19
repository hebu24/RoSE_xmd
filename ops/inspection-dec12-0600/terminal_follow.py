"""Capture a terminal LIBERO job and validate its latest complete state before resubmission."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import torch
from safetensors import safe_open

out=Path('/grogu/user/buh/outputs/rose-paper-dec10')
root=Path('/home/buh/rose-paper-dec10')
visit=out/'inspection-20261212T0600'
allowed={'dp':{'4241091':'rose-paper-ce-dp'},'dit':{'4241092':'rose-paper-ce-dit','4240042':'rose-paper-ip_random'},'stc':{'4241093':'rose-paper-ce-stc'}}
method,old=sys.argv[1:3]
assert old.isdecimal() and method in allowed
allowed_children=allowed[method]
budget,batch,interval=(300000,96,2000) if method=='stc' else (200000,128,5000)
run=out/method
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def cmd(*args):return subprocess.check_output(args,text=True).strip()
def queue():
    return [line.split('|') for line in cmd('squeue','-r','-u','buh','-h','-o','%i|%j|%T|%E').splitlines()]
def validate(ck, journal):
    step=int(ck.name)
    state=ck/'training_state'
    groups=read(state/'optimizer_param_groups.json')
    assert groups and read(state/'training_step.json')['step']==read(state/'scheduler_state.json')['last_epoch']==step
    assert 0<step<=budget and step%1000==0
    for p in [ck/'pretrained_model/model.safetensors',state/'optimizer_state.safetensors',state/'rng_state.safetensors']:
        with safe_open(p,framework='pt',device='cpu') as f:
            assert f.keys()
            if p.name.startswith('rng'):
                assert set(('py_rng_state','np_rng_state_values','torch_rng_state','torch_cuda_rng_state'))<=set(f.keys())
            for key in f.keys():
                t=f.get_tensor(key)
                assert t.numel()>0
                if t.is_floating_point():assert all(torch.isfinite(x).all() for x in t.reshape(-1).split(1000000)),(p,key)
    s=torch.load(state/'paper_sampler.pt',map_location='cpu',weights_only=False)
    assert s['step']==step and s['source'].endswith('refmix_train') and s['order'].numel()>=s['used']>0
    assert len(s['numpy'])==5 and s['python']
    cfg=read(ck/'pretrained_model/train_config.json')
    assert Path(cfg['output_dir'])==run and cfg['batch_size']==batch and cfg['seed']==1000 and cfg['steps']==budget
    rows=[json.loads(line) for line in journal.read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(interval,step+1,interval))
    for row in rows:
        expected=None
        for part in ([row['metrics']] if method=='stc' else [row['metrics'],row['metrics']['paired_repaint']]):
            e=part['per_episode']
            ids=[tuple(x[k] for k in ('mam_episode_index','task_id','mask_type_slot','source_episode_id','init_state_id','diffusion_seed')) for x in e]
            assert len(e)==len({x[0] for x in ids})==50 and all(math.isfinite(x['ce_l2']) for x in e)
            assert expected is None or ids==expected
            expected=ids
    return dict(step=step,rounds=len(rows),sampler_used=s['used'],checkpoint={str(p.relative_to(ck)):sha(p) for p in ck.rglob('*') if p.is_file()})
if sys.argv[3:]==['--test']:
    # Exercise the identical state checker on the frozen 00:01 snapshot.
    snap=visit/'snapshot-4246297'/method
    ck,=[p for p in (snap/'checkpoints').iterdir() if (p/'training_state').is_dir()]
    report=validate(ck,snap/'logs/eval_metrics.jsonl')
    print(method,report['step'],report['rounds'],len(report['checkpoint']),flush=True)
    sys.exit()
assert len(sys.argv)==3
dest=visit/('terminal-'+old)
dest.mkdir(exist_ok=True)
status=cmd('sacct','-X','--duplicates','-nP','-j',old,'-o','JobIDRaw,JobName%50,State,ExitCode,Partition,NodeList')
(dest/'accounting.txt').write_text(status+'\n')
rows=[r.split('|') for r in status.splitlines() if r.split('|')[0]==old]
assert len(rows)==1 and rows[0][1]=='rose-paper-'+method
_,_,state,code,partition,node=rows[0]
if state=='COMPLETED' and code=='0:0':
    assert (out/(method+'.done')).exists()
    sys.exit(0)
assert state in ('TIMEOUT','PREEMPTED'),state
assert re.fullmatch(r'grogu-\d+-\d+',node)
def candidates():
    q=queue()
    assert not any(r[0]==old or r[1]=='rose-paper-'+method for r in q),'Active or requeued copy'
    children={}
    for j,name,status,deps in q:
        if re.search(r'\bafterok:'+old+r'\b',deps):
            assert allowed_children.get(j)==name and status=='PENDING'
            assert re.fullmatch('afterok:'+old+r'(\([^)]*\))?',deps),deps
            children[j]=name
    assert any(name=='rose-paper-ce-'+method for name in children.values())
    return children
lock=(out/(method+'.lock')).open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
children=candidates()
assert not (out/(method+'.done')).exists()
deployment=read(root/'ops/deployment.json')
for key,base in [('ops_sha256',root/'ops'),('deployment_source_hashes',root)]:
    for name,expected in deployment[key].items():assert sha(base/name)==expected,name
ck=(run/'checkpoints/last').resolve(strict=True)
assert ck.parent==run/'checkpoints'
journal=run/'logs/eval_metrics.jsonl'
for f in [out/'logs'/(method+'-'+old+'.log'),journal,run/'logs/train_metrics.jsonl',out/(method+'.config.json')]:
    shutil.copyfile(f,dest/f.name)
# Preserve the state fingerprint and original journals; the new trainer consumes this exact immutable directory.
evidence=validate(ck,journal)
evidence.update(old=old,terminal=state,exit_code=code,node=node,children=children,queue=queue(),
                checkpoint_path=str(ck),free_bytes=shutil.disk_usage(out).free)
(dest/'verified.json').write_text(json.dumps(evidence,indent=2))
assert evidence['free_bytes']>2*sum(p.stat().st_size for p in ck.rglob('*') if p.is_file())
assert candidates()==children and (run/'checkpoints/last').resolve()==ck
# Prefer a multiday dheld allocation when the predicted start is close. Otherwise let both authorized partitions compete for a one-day slice.
from datetime import datetime
common=['--no-requeue','-N1','-n1','-c5','--mem=48G','--gres=gpu:1','-x',','.join(sorted({node,'grogu-3-20','grogu-3-30','grogu-1-20'})),
        '-C','rtx3090|6000Blackwell|A6000Ada|A6000|A5000|rtx6000|rtx2080ti']
if method=='dit':
    # The user keeps DiT on the same Blackwell node across allocations.
    i=common.index('-x')
    del common[i:i+2]
    common[-1]='6000Blackwell'
if method=='stc':
    original=cmd('sacct','-XnP','-j',old,'-o','ReqMem,ReqCPUS')
    memory,cpus=original.split('|')
    assert re.fullmatch(r'[0-9]+[MG]n?', memory) and cpus.isdigit()
    common[common.index('--mem=48G')]='--mem='+memory.rstrip('n')
    common[common.index('-c5')]='-c'+cpus
    common[-1]='6000Blackwell|rtx3090|A6000Ada|A6000|A5000|H200'
config=[['-p','dheld','-t','7-00:00:00'],['-p','all','-t','1-00:00:00'],['-p','dheld','-t','1-00:00:00']]
if method=='dit':
    config=[['-p','dheld','-w','grogu-4-23','-t','5-00:00:00']]
entry=[str(root/'ops/job.sh'),'policy',method]
pred=[]
for option in config:
    check=subprocess.run(['sbatch','--test-only',*option,*common,*entry],capture_output=True,text=True)
    result=check.stdout+check.stderr
    pred.append(result)
times=[]
for s in pred:
    found=re.search(r'to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)',s)
    times.append(datetime.fromisoformat(found[1]) if found else None)
near=[t for t in times[1:] if t is not None]
prefer_long=times[0] is not None and (not near or (times[0]-min(near)).total_seconds()<=3600)
option=config[0] if method=='dit' or prefer_long else ['-p','dheld,all','-t','1-00:00:00']
(dest/'selection.json').write_text(json.dumps(dict(test_only=pred,chosen=option),indent=2))
assert candidates()==children
# This job is the CPU-only validator. The new GPU job becomes eligible only on successful completion of the validator.
assert not (dest/'submitted.json').exists()
new=cmd('sbatch','--parsable','--dependency=afterok:'+os.environ['SLURM_JOB_ID'],*common,*option,'-J','rose-paper-'+method,
        '-o',str(out/'logs'/(method+'-%j.log')),'--chdir='+str(root),*entry)
assert new.isdigit(),new
(dest/'submitted.json').write_text(json.dumps(dict(new=new,old=old,step=evidence['step'],children=children)))
for j,name in children.items():
    current=next(r for r in queue() if r[0]==j)
    assert current[1]==name and current[2]=='PENDING' and current[3].startswith('afterok:'+old)
    cmd('scontrol','update','JobId='+j,'Dependency=afterok:'+new)
    assert any(r[0]==j and r[3].startswith('afterok:'+new+'(') for r in queue())
print(method,'replacement',new,'verified step',evidence['step'],'rebound',list(children),flush=True)
