"""Split Lift's independent reference conditions over GPUs after prior jobs finish."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--condition',choices=['clean','reference:.1'],required=True)
    p.add_argument('--wait-for',type=Path,required=True)
    p.add_argument('--wait-mode',choices=['state','result'],default='state')
    a=p.parse_args()
    out=ROOT/'outputs/rebuttal_lambda_20261108'
    status=out/f'lift_lane_gpu{a.gpu}.json'
    state=dict(pid=os.getpid(),gpu=a.gpu,condition=a.condition,state='WAITING',wait_for=str(a.wait_for))
    status.write_text(json.dumps(state,indent=2))
    while True:
        try:prior=json.loads(a.wait_for.read_text())
        except (FileNotFoundError,json.JSONDecodeError):prior={}
        if prior and (a.wait_mode=='result' or prior.get('state')=='COMPLETE'):break
        if prior.get('state')=='FAILED':raise RuntimeError('Previous queue failed')
        time.sleep(10)
    destination=out/'LiftPegUpright-v1'/('lane_'+a.condition.replace(':','_'))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
             OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',
             VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_eval.py')),'--task','LiftPegUpright-v1',
         '--output',str(destination),'--envs','25','--episodes','50','--conditions',a.condition]
    with (out/f'LiftPegUpright-v1_gpu{a.gpu}.log').open('a') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        state.update(state='RUNNING',child_pid=child.pid,argv=cmd)
        status.write_text(json.dumps(state,indent=2));code=child.wait()
    if code:
        state.update(state='FAILED',returncode=code);status.write_text(json.dumps(state,indent=2))
        raise RuntimeError(f'Lift lane failed: {code}')
    files=list(destination.glob(a.condition.replace(':','_')+'_lambda_*'))
    # Publish result JSON last, after its trace directory and noise audit are available.
    for file in sorted(files,key=lambda f:f.is_file() and f.suffix=='.json' and not f.stem.endswith('_noise')):
        target=destination.parent/file.name
        if target.exists():raise RuntimeError(f'Refusing to overwrite {target}')
        file.rename(target)
    state.update(state='COMPLETE',finished=time.time());status.write_text(json.dumps(state,indent=2))


if __name__=='__main__':main()
