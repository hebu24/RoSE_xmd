"""Run the fixed lambda protocol, saving each completed condition independently."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--envs',type=int,default=25)
    parser.add_argument('--tasks',nargs='+',default=['PokeCube-v1','PickCube-v1','LiftPegUpright-v1'])
    parser.add_argument('--wait-for',type=Path)
    a=parser.parse_args()
    out=ROOT/'outputs/rebuttal_lambda_20261108'
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/f'queue_gpu{a.gpu}.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
             OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',
             VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',PYTHONPATH=str(ROOT.parent/'ManiSkill'))
    state=dict(pid=os.getpid(),gpu=a.gpu,tasks=a.tasks,started=time.time())
    path=out/f'queue_gpu{a.gpu}.json'
    if a.wait_for:
        while True:
            try:
                previous=json.loads(a.wait_for.read_text())
            except (FileNotFoundError,json.JSONDecodeError):
                previous={}
            if previous.get('state')=='COMPLETE':
                break
            if previous.get('state')=='FAILED':
                raise RuntimeError(f'Prior queue failed: {a.wait_for}')
            state.update(state='WAITING',wait_for=str(a.wait_for))
            path.write_text(json.dumps(state,indent=2))
            time.sleep(10)
    for task in a.tasks:
        cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_eval.py')),
             '--task',task,'--output',str(out/task),'--envs',str(a.envs),'--episodes','50']
        with (out/(task+'.log')).open('a') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            state.update(state='RUNNING',task=task,child_pid=child.pid,argv=cmd)
            path.write_text(json.dumps(state,indent=2))
            code=child.wait()
        if code:
            state.update(state='FAILED',returncode=code)
            path.write_text(json.dumps(state,indent=2))
            raise RuntimeError(f'{task}: exit {code}')
    state.update(state='COMPLETE',finished=time.time())
    path.write_text(json.dumps(state,indent=2))


if __name__=='__main__':
    main()
