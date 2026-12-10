"""Run a frozen nominal test protocol after inspecting validation evidence."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from pipeline import ROOT,BASE,SCRIPTS,run,evaluation_runtime


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--gpu',default='0');a=p.parse_args()
    work=BASE/'tasks'/a.task;freeze=work/'FINAL_PROTOCOL.json'
    runtime=evaluation_runtime(work,SCRIPTS)
    evidence={}
    for variant in ('random','specific'):
        summary=json.loads((work/'evaluation'/f'val_{variant}'/'summary.json').read_text())
        if summary['episodes']!=20:raise ValueError('Incomplete validation')
        ck=work/'policy'/f'{variant}.pt';digest=hashlib.sha256(ck.read_bytes()).hexdigest()
        if digest!=summary['checkpoint_sha256']:raise ValueError('Validation checkpoint mismatch')
        evidence[variant]=dict(checkpoint_sha256=digest,validation=summary)
    protocol=dict(task=a.task,split='test',seed_start=20000,episodes=50,max_actions=250,execute=4,diffusion_steps=20,
                  controller='planning_no_collision_check',variants=['random','specific','specific_blank'],evidence=evidence)
    if runtime!=SCRIPTS:protocol['runtime_id']=runtime.name
    previous=json.loads(freeze.read_text()) if freeze.exists() else None
    # Preserve legacy completed experiments; new runs also freeze reset/runtime code.
    if previous is None or 'evaluation_sources' in previous:
        names=('evaluate.py','cached_reset.py','scene_snapshot.py','environment.py','geometry.py',
               'model.py','attempt_log.py','rotation_continuity.py','run_sim.sh')
        protocol['evaluation_sources']={name:hashlib.sha256((runtime/name).read_bytes()).hexdigest() for name in names}
    if freeze.exists() and json.loads(freeze.read_text())!=protocol:raise ValueError('Frozen final protocol differs; do not silently retest')
    if previous is None:
        archived=work/'frozen_runtime';archived.mkdir(exist_ok=True)
        for name in protocol['evaluation_sources']:shutil.copy2(runtime/name,archived/name)
    freeze.write_text(json.dumps(protocol,indent=2))
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=a.gpu
    for variant in protocol['variants']:
        checkpoint='specific' if variant.endswith('_blank') else variant
        cmd=['bash',SCRIPTS/'run_sim.sh',runtime/'evaluate.py','--task',a.task,'--checkpoint',work/'policy'/f'{checkpoint}.pt',
             '--plans',work/'plans/test','--inputs',BASE/'data'/a.task/'test','--output',work/'evaluation'/f'test_{variant}',
             '--start',20000,'--count',50]
        if variant.endswith('_blank'):cmd+=['--blank']
        run(cmd,work/f'eval_test_{variant}.log',env)


if __name__=='__main__':main()
