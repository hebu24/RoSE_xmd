"""Continue evaluation lanes after the already-running Lift/Poke noise sweeps."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from common import ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);a=p.parse_args()
    out=ROOT/'outputs/rebuttal_progress_20261108'
    first='LiftPegUpright-v1' if a.gpu==0 else 'PokeCube-v1'
    launch=json.loads((out/(first+'.launch.json')).read_text())
    initial=["clean"]+[f'{mode}_{sigma}' for mode in ['reference','stpm'] for sigma in ['.02','.05','.1','.2']]
    state=out/f'lane{a.gpu}.json'
    while not all((out/first/(name+'.json')).exists() for name in initial):
        try:os.kill(launch['pid'],0)
        except ProcessLookupError:raise RuntimeError(f'Initial evaluator stopped before completing {first}')
        state.write_text(json.dumps(dict(state='WAITING_INITIAL',task=first)))
        time.sleep(10)
    # Allow the initial evaluator to close all rendering subprocesses.
    while Path(f'/proc/{launch["pid"]}').exists():
        status=Path(f'/proc/{launch["pid"]}/stat').read_text().split()[2]
        if status=='Z':break
        time.sleep(2)
    pick_conditions=(['clean','reference:.02','reference:.05','reference:.1','reference:.2'] if a.gpu==0
                     else ['stpm:.02','stpm:.05','stpm:.1','stpm:.2','astra'])
    jobs=[(first,out/first,['astra']),('PickCube-v1',out/'PickCube-v1'/f'lane{a.gpu}',pick_conditions)]
    for task,destination,conditions in jobs:
        tag=f'{task}_lane{a.gpu}_'+('astra' if task==first else 'pick')
        cmd=[str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'scripts/rebuttal_progress_20261108/run_eval.py'),
             '--task',task,'--output',str(destination),'--envs','25','--episodes','50','--conditions',*conditions,
             '--astra',str(out/'astra_references.json')]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
                 MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(ROOT.parent/'ManiSkill'))
        with (out/(tag+'.log')).open('x') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            state.write_text(json.dumps(dict(state='RUNNING',task=task,pid=child.pid,conditions=conditions)))
            code=child.wait()
        if code:
            state.write_text(json.dumps(dict(state='FAILED',task=task,returncode=code,log=tag+'.log')))
            raise RuntimeError(f'{tag}: exit {code}')
    state.write_text(json.dumps(dict(state='COMPLETE')))

if __name__=='__main__':main()
