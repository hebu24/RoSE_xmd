"""Durable paired-data reproduction queue; original runs finish first."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import bootstrap

ACTIVE=None
STOP=False


def stop(*_):
    global STOP
    STOP=True
    if ACTIVE is not None:
        ACTIVE.send_signal(signal.SIGTERM)
    else:raise SystemExit(0)


def cached_reset_failure(args,started):
    """Only unfinished, pre-action cached-scene failures are safe to retry."""
    args=list(map(str,args))
    if len(args)<3 or Path(args[2]).name!='evaluate.py':return None
    if not all(flag in args for flag in ('--output','--start','--count','--inputs','--plans')):return None
    output=Path(args[args.index('--output')+1]);attempts=output/'attempts.jsonl'
    try:
        row=json.loads(attempts.read_text().splitlines()[-1])
        match=re.fullmatch(r"RuntimeError\('Cached scene still differs after 5 initialization attempts for seed (\d+); episode remains pending'\)",row.get('error',''))
        if row.get('status')!='infrastructure_error' or row.get('time',0)<started or not match:return None
        seed=int(match.group(1));start=int(args[args.index('--start')+1]);count=int(args[args.index('--count')+1])
        if row['seed']!=seed or not start<=seed<start+count or (output/f'{seed:06d}.json').exists():return None
        source=Path(args[args.index('--inputs')+1])/f'{seed:06d}.npz'
        plan=Path(args[args.index('--plans')+1])/f'{seed:06d}.json'
        source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
        if json.loads(plan.read_text())['input_sha256']!=source_sha:return None
        completed=len(list(output.glob('[0-9]*.json')))
        return dict(seed=seed,planned=count,completed=completed,pending=count-completed,
                    input_sha256=source_sha,plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),error=row['error'])
    except (OSError,ValueError,KeyError,IndexError):return None


def run(args,log,env):
    global ACTIVE
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as f:
        for retry in range(3):
            started=time.time()
            f.write(json.dumps(dict(command=list(map(str,args)),time=started,initialization_retry=retry))+'\n');f.flush()
            ACTIVE=subprocess.Popen(list(map(str,args)),cwd=bootstrap.ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            code=ACTIVE.wait();ACTIVE=None
            if STOP:raise SystemExit(0)
            if not code:return
            failure=cached_reset_failure(args,started)
            if retry==2 or failure is None:break
            # Same command/cache/seed; completed episodes are skipped by the
            # frozen evaluator. Never retry a policy outcome or remove failures.
            with log.with_suffix(log.suffix+'.initialization_retries.jsonl').open('a') as evidence:
                evidence.write(json.dumps(dict(time=time.time(),retry=retry+1,**failure))+'\n')
    raise RuntimeError(f'Command failed ({code}); inspect {log}')


def status(path,**fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(time=time.time(),**fields),indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['collect','paired'],required=True)
    p.add_argument('--tasks',nargs='+',required=True);p.add_argument('--gpu',default='0')
    p.add_argument('--workers',type=int,choices=(4,8,16),default=4)
    a=p.parse_args();base=bootstrap.BASE;scripts=bootstrap.SCRIPTS;here=bootstrap.HERE
    base.mkdir(parents=True,exist_ok=True)
    lock=(base/f'{a.mode}_{a.gpu}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu)
    python=bootstrap.ROOT/'.venv-3dfa/bin/python'
    old_python=bootstrap.ROOT/'.venv-colosseum/bin/python'
    state=base/f'status_{a.mode}_{a.gpu}.json'
    if a.mode=='collect':
        for task in a.tasks:
            data=base/'data'/task/'train'
            if (data/'DATA_DONE.json').exists():continue
            status(state,task=task,stage='rgbd_collection')
            run(['bash',scripts/'run_sim.sh',here/'collect_rgbd.py','--task',task,'--output',data],base/f'collect_{task}.log',env)
        status(state,stage='collection_complete');return
    def original_complete():
        original=bootstrap.ROOT/'outputs/hamster_colosseum/tasks'
        for task in a.tasks:
            for variant in ('random','specific','specific_blank'):
                p=original/task/'evaluation'/f'test_{variant}'/'summary.json'
                if not p.exists() or json.loads(p.read_text())['episodes']!=50:return False
        return True
    while not original_complete() or subprocess.run(['systemctl','--user','is-active','--quiet',f'rose-hamster-train-gpu{a.gpu}.service']).returncode==0:
        status(state,stage='waiting_original_evaluation');time.sleep(30)
    # Complete all equal-update comparisons first; longer baseline budget is
    # predeclared and never selected based on test outcomes.
    for budget in (50000,500000):
        for task in a.tasks:
            work=base/'tasks'/task;data=base/'data'/task/'train';features=base/'features'/task
            while not (data/'DATA_DONE.json').exists():
                status(state,task=task,stage='waiting_shared_rgbd',budget=budget);time.sleep(30)
            if budget==50000:
                status(state,task=task,stage='frozen_feature_cache',budget=budget)
                run([python,here/'features.py','--data',data,'--output',features],work/'features.log',env)
            status(state,task=task,stage='3dfa_training',budget=budget)
            stride=1 if task=='open_drawer' else 4
            run([python,here/'train.py','--data',data,'--features',features,'--output',work/'3dfa',
                 '--steps',500000,'--until-step',budget,'--stride',stride,'--microbatch',64,
                 '--workers',a.workers],work/'train_3dfa.log',env)
            status(state,task=task,stage='validation_then_frozen_test',budget=budget)
            models=[(f'3dfa_{budget}',work/'3dfa'/f'step_{budget}.pt',here/'evaluate.py',here/'run_sim.sh')]
            if budget==50000:
                models.extend([(f'rose_{stage}',work/'rose'/f'{stage}.pt',scripts/'runtimes/force_optional_v1/evaluate.py',scripts/'run_sim.sh') for stage in ('random','specific')])
            for name,checkpoint,evaluator,sim in models:
                # Evaluate the ready baseline before waiting for an external RoSE upload.
                if name=='rose_random':
                    if (work/'EXTERNAL_ROSE.json').exists():
                        while not (work/'rose/UPLOAD_READY.json').exists():
                            status(state,task=task,stage='waiting_external_rose_upload',budget=budget);time.sleep(30)
                        upload=json.loads((work/'rose/UPLOAD_READY.json').read_text())
                        assert upload['task']==task
                        for filename,digest in upload['sha256'].items():
                            assert hashlib.sha256((work/'rose'/filename).read_bytes()).hexdigest()==digest
                        for row in upload['shared_projection']['records']:
                            assert hashlib.sha256((data/row['file']).read_bytes()).hexdigest()==row['source_sha256']
                    else:
                        status(state,task=task,stage='paired_rose_training',budget=budget)
                        run([old_python,scripts/'train.py','--data',data,'--output',work/'rose','--stride',stride,
                             '--microbatch',64],work/'train_rose.log',env)
                status(state,task=task,stage='validation_then_frozen_test',budget=budget,model=name)
                for split,start,count in [('val',10000,20),('test',20000,50)]:
                    if split=='test':
                        evidence=json.loads((work/'evaluation'/f'val_{name}'/'summary.json').read_text())
                        assert evidence['episodes']==20
                        protocol=work/f'FINAL_{name}.json'
                        value=dict(model=name,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                   validation=evidence,seed_start=20000,episodes=50,variants=['guided','blank'],
                                   shared_dataset=str(data),evaluation_sha256=hashlib.sha256(evaluator.read_bytes()).hexdigest())
                        if protocol.exists() and json.loads(protocol.read_text())!=value:raise RuntimeError('Paired test freeze changed')
                        protocol.write_text(json.dumps(value,indent=2))
                    for blank in ([False] if split=='val' else [False,True]):
                        output=work/'evaluation'/f'{split}_{name}{"_blank" if blank else ""}'
                        cmd=['bash',sim,evaluator,'--task',task,'--checkpoint',checkpoint,
                             '--inputs',bootstrap.ROOT/'outputs/hamster_colosseum/data'/task/split,
                             '--plans',bootstrap.ROOT/'outputs/hamster_colosseum/tasks'/task/'plans'/split,
                             '--output',output,'--start',start,'--count',count]
                        if blank:cmd+=['--blank']
                        run(cmd,work/f'eval_{split}_{name}{"_blank" if blank else ""}.log',env)
            status(state,task=task,stage='budget_evaluation_complete',budget=budget)
            run([python,here/'report.py'],work/'report.log',env)
    status(state,stage='assigned_tasks_complete',scope='initial six-task paired reproduction; eleven-task roster still required')


if __name__=='__main__':main()
