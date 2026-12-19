"""Schedule immutable Lift EMA evaluations; publish only complete canonical pairs."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/buh/rose-paper-dec10')
OPS = ROOT/'ops/parallel-eval-dec18'
OUT = Path('/grogu/user/buh/outputs/rose-paper-dec10')
WORK = OUT/'joint/LiftPegUpright-v1'
RUN = WORK/'runs/dit'
QUEUE = WORK/'parallel-eval'
MODES = ('plain','repaint')
SMALL = 'rtx2080ti|3080ti|rtx3090'
PYTHON = '/grogu/user/buh/envs/rose-paper-dec10-ms/.venv/bin/python'

def load(path):
    return json.loads(path.read_text())

def save(path,data):
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

@contextmanager
def locked(path):
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield

def shell(*args):
    return subprocess.check_output(list(map(str,args)),text=True).strip()

def check_report(dest,mode,identity):
    report=load(dest/'metrics.json')
    ce=load(dest/'per_episode_ce.json')
    assert report['mode']==mode and report['episodes']==len(ce)==100 and report['seed']==1
    assert len(set(report['source_indices']))==len(report['reset_seeds'])==100
    assert (report['source_indices'],report['reset_seeds'])==identity
    assert len({r['demo_local_idx'] for r in ce})==100 and all(math.isfinite(r['point_error_raw_mean']) for r in ce)
    assert report['ce_l2']['num_total_valid_ce']==100
    assert abs(sum(bool(r['success_once']) for r in ce)/100-report['metrics']['success_once'])<1e-7
    return report

def reference_ids(mode):
    pair=WORK/'paired/245000'
    data=load(pair/load(pair/'paired.json')['reports'][mode]/'metrics.json')
    return (data['source_indices'],data['reset_seeds'])

def run_eval(ck,dest,mode,entry):
    suite=ROOT/'scripts/maniskill_paper_suite_20261102'
    dit=ROOT/'scripts/dit_stc_20261102'
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[suite/'source',dit/'source',suite/'dependencies',suite,dit,ROOT/'ManiSkill'])))
    cmd=[PYTHON,str(entry),'--checkpoint',str(ck),'--dit-run',str(RUN),'--mam-work',str(WORK),'--output',str(dest),'--sources','20']
    if mode=='plain':
        cmd.append('--plain')
    subprocess.run(cmd,env=env,cwd=WORK,check=True)

def worker(step,mode):
    state=QUEUE/str(step); pair=WORK/'paired'/f'{step:06d}'
    with locked(state/(mode+'.worker.lock')):
        if (pair/'paired.json').exists():
            return
        final=pair/(mode+'-offload')
        if not final.exists():
            ck=state/'weight.pt'
            assert digest(ck)==load(state/'input.json')['sha256']
            import torch
            payload=torch.load(ck,map_location='cpu',weights_only=False)
            assert payload['iteration']==step and 'ema_agent' in payload
            del payload
            dest=state/(mode+'-'+os.environ['SLURM_JOB_ID']+'-'+str(time.time_ns()))
            run_eval(ck,dest,mode,ROOT/'scripts/maniskill_paper_suite_20261102/repaint_eval.py')
            check_report(dest,mode,reference_ids(mode))
            dest.rename(final)
        with locked(state/'dispatch.lock'):
            finalize(step,state,pair)

def finalize(step,state,pair):
    if not (pair/'paired.json').exists():
        if not all((pair/(m+'-offload')/'metrics.json').is_file() for m in MODES):
            return False
        for mode in MODES:
            check_report(pair/(mode+'-offload'),mode,reference_ids(mode))
        save(pair/'paired.json',dict(step=step,weight_sha256=load(state/'input.json')['sha256'],
                                     reports={m:m+'-offload' for m in MODES}))
    (state/'weight.pt').unlink(missing_ok=True)
    return True

def schedule(step):
    state=QUEUE/str(step); pair=WORK/'paired'/f'{step:06d}'
    with locked(state/'dispatch.lock'):
        if finalize(step,state,pair):
            return
        for mode in MODES:
            if (pair/(mode+'-offload')/'metrics.json').is_file():
                continue
            name=f'rose-ms-Lift-{mode}-{step}'
            if shell('squeue','-h','-u','buh','-n',name,'-o','%i'):
                continue
            attempts=state/(mode+'-jobs.json')
            jobs=load(attempts) if attempts.exists() else []
            if jobs:
                # A worker can disappear from squeue before its NFS rename is visible
                # on this node. Only an accounted terminal failure permits a retry.
                rows=shell('sacct','-XnP','-j',','.join(jobs),'-o','JobIDRaw,State,ExitCode').splitlines()
                status={job:(state,code) for job,state,code in (r.split('|') for r in rows)}
                if any(j not in status for j in jobs):
                    continue
                if any(status[j]==('COMPLETED','0:0') for j in jobs):
                    continue
                terminal={'FAILED','PREEMPTED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','CANCELLED','BOOT_FAIL','DEADLINE'}
                if any(status[j][0].split()[0] not in terminal for j in jobs):
                    continue
                if len(jobs)>=3:
                    raise RuntimeError(f'{name} needs review after {jobs}: {status}')
            jid=shell('sbatch','--parsable','--no-requeue','-p','dheld,all','--exclude=grogu-3-20,grogu-3-30',
                      '--gres=gpu:1','-C',SMALL,'-c4','--mem=20G','-t','03:00:00','-J',name,
                      '-o',state/(mode+'-%j.log'),ROOT/'ops/ms_train.sh','parallel-eval-dec18/worker',f'{step},{mode}')
            jobs.append(jid);save(attempts,jobs)
            # A terminal worker triggers a CPU-only retry check, including after preemption.
            shell('sbatch','--parsable','--no-requeue','-p','dheld,all','-c1','--mem=256M','-t','00:05:00',
                  '-J',f'rose-ms-Lift-pair-check-{step}','-d','afterany:'+jid,'-o',state/'retry-%j.log',
                  '--wrap='+PYTHON+' '+str(OPS/'lift.py')+' reconcile '+str(step))

def enqueue(step):
    pair=WORK/'paired'/f'{step:06d}'
    pair.mkdir(exist_ok=True,parents=True)
    state=QUEUE/str(step);state.mkdir(exist_ok=True,parents=True)
    source=RUN/'checkpoints/paired.pt'
    expected=digest(source)
    if (pair/'paired.json').exists():
        assert load(pair/'paired.json')['weight_sha256']==expected
        if step==300000:
            wait_for_pairs()
        return
    # Limit the extra live checkpoints to three (about 1.24 GB for Lift).
    while True:
        pins=[p for p in QUEUE.glob('*/weight.pt') if p.parent.name.isdecimal()]
        if len(pins)<3 or (state/'weight.pt') in pins:
            break
        for pin in pins: schedule(int(pin.parent.name))
        time.sleep(20)
    with locked(state/'dispatch.lock'):
        if (state/'input.json').exists():
            assert load(state/'input.json')['sha256']==expected
        if not (state/'weight.pt').exists():
            os.link(source,state/'weight.pt')
        assert digest(state/'weight.pt')==expected
        save(state/'input.json',dict(step=step,sha256=expected))
    schedule(step)
    if step==300000:
        wait_for_pairs()

def wait_for_pairs():
    # The existing trainer consumes all 60 pair receipts immediately after the final step.
    while True:
        missing=[s for s in range(5000,300001,5000)
                 if not (WORK/'paired'/f'{s:06d}'/'paired.json').is_file()]
        if not missing:
            return
        for s in missing:
            schedule(s)
        time.sleep(20)

if __name__=='__main__':
    if sys.argv[1]=='reconcile':
        schedule(int(sys.argv[2]))
    else:
        assert sys.argv[1]=='enqueue'
        enqueue(int(sys.argv[2]))
