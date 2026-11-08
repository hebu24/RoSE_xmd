"""Durable sequential GPU1 evaluation queue; never starts training."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/rebuttal_bice_20261108'
OUT.mkdir(parents=True,exist_ok=True)
lock=(OUT/'queue.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
         OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',
         VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',
         PYTHONPATH=str(ROOT.parent/'ManiSkill'))
jobs=[('PickCube-v1',method,True) for method in ['ip','stc','repaint']]
jobs += [(task,method,False) for task in ['PickCube-v1','LiftPegUpright-v1','PokeCube-v1']
         for method in ['ip','stc','repaint']]
state=dict(pid=os.getpid(),gpu=1,formal_rollouts=2250,started=time.time())
for index,(task,method,smoke) in enumerate(jobs):
    name=('smoke_' if smoke else '')+task+'_'+method
    destination=OUT/name
    if (destination/'summary.json').exists():
        continue
    cmd=[sys.executable,'-u',str(ROOT/'scripts/rebuttal_bice_20261108/run_eval_bice.py'),
         '--task',task,'--method',method,'--output',str(destination),
         '--sources','2' if smoke else '50','--envs','2' if smoke else '25']
    if smoke:
        cmd+=['--smoke']
    with (OUT/(name+'.log')).open('a') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        state.update(state='RUNNING',job=name,index=index,child_pid=child.pid,argv=cmd)
        (OUT/'queue.json').write_text(json.dumps(state,indent=2))
        code=child.wait()
    if code:
        state.update(state='FAILED',returncode=code)
        (OUT/'queue.json').write_text(json.dumps(state,indent=2))
        raise RuntimeError(f'{name} failed with {code}')
state.update(state='COMPLETE',finished=time.time())
(OUT/'queue.json').write_text(json.dumps(state,indent=2))
