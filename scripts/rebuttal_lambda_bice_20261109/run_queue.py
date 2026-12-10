"""Run clean-reference action replays on one GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--tasks',nargs='+',required=True);a=p.parse_args()
    out=ROOT/'outputs/rebuttal_lambda_bice_20261109';out.mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
             OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    state=dict(pid=os.getpid(),gpu=a.gpu,tasks=a.tasks);path=out/f'queue_gpu{a.gpu}.json'
    for task in a.tasks:
        cmd=[sys.executable,'-u',str(Path(__file__).with_name('replay.py')),'--task',task]
        with (out/(task+'.log')).open('a') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            state.update(state='RUNNING',task=task,child_pid=child.pid)
            path.write_text(json.dumps(state,indent=2));code=child.wait()
        if code:
            state.update(state='FAILED',returncode=code);path.write_text(json.dumps(state,indent=2))
            raise RuntimeError(f'{task} failed')
    state.update(state='COMPLETE');path.write_text(json.dumps(state,indent=2))


if __name__=='__main__':main()
