"""Same frozen scenes, HAMSTER caches, success conditions and action budget as RoSE."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import time
import bootstrap
import numpy as np
import torch
from policy import HamsterFlowActor
from data import path_tokens
from collect_rgbd import enable_depth,observations
from modeling.encoder.text.clip import ClipTokenizer
import environment
sys.path.insert(0,str(bootstrap.SCRIPTS/'runtimes/force_optional_v1'))
import cached_reset
from attempt_log import attempt_log


def make_rgbd_env(*args,**kwargs):
    env,task=environment.make_env(*args,**kwargs);enable_depth(task)
    return env,task


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--plans',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--start',type=int,default=10000)
    p.add_argument('--count',type=int,default=20);p.add_argument('--blank',action='store_true')
    p.add_argument('--max-actions',type=int,default=250);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if a.start>=20000 and (ck['config']['demos']<100 or ck['step']<50000):
        raise RuntimeError('Formal test requires the full data and a declared training checkpoint')
    model=HamsterFlowActor().cuda().eval();model.load_state_dict(ck['model']);tokenizer=ClipTokenizer()
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    protocol=dict(task=a.task,checkpoint_sha256=digest,seed_start=a.start,episodes=a.count,blank=a.blank,
                  max_actions=a.max_actions,execute=4,flow_steps=5,
                  source_sha256={n:hashlib.sha256((bootstrap.HERE/n).read_bytes()).hexdigest() for n in ('policy.py','data.py','evaluate.py','collect_rgbd.py')})
    protocol['runtime_sha256']={str(p.relative_to(bootstrap.SCRIPTS)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [bootstrap.SCRIPTS/'environment.py',bootstrap.SCRIPTS/'geometry.py',
                  *[bootstrap.SCRIPTS/'runtimes/force_optional_v1'/n for n in ('cached_reset.py','scene_snapshot.py','attempt_log.py')]]}
    freeze=a.output/'PROTOCOL.json'
    if freeze.exists() and json.loads(freeze.read_text())!=protocol:raise RuntimeError('Frozen baseline evaluation changed')
    freeze.write_text(json.dumps(protocol,indent=2));cached_reset.make_env=make_rgbd_env
    for seed in range(a.start,a.start+a.count):
        dest=a.output/f'{seed:06d}.json'
        if dest.exists():
            if json.loads(dest.read_text())['checkpoint_sha256']!=digest:raise RuntimeError('Result checkpoint mismatch')
            continue
        with attempt_log(a.output,seed,'3dfa_closed_loop'):
            torch.manual_seed(seed);np.random.seed(seed);source=a.inputs/f'{seed:06d}.npz'
            plan=json.loads((a.plans/f'{seed:06d}.json').read_text())
            if hashlib.sha256(source.read_bytes()).hexdigest()!=plan['input_sha256']:raise RuntimeError('Plan input mismatch')
            record=dict(task=a.task,seed=seed,checkpoint_sha256=digest,success=False,blank=a.blank,max_actions=a.max_actions,
                        policy='reconstructed_3dfa_hamster',checkpoint_step=ck['step'],perturbation='none')
            if plan['status']!='ok' and not a.blank:
                record.update(status='invalid_plan',actions=0)
            else:
                initial=np.load(source);state=None
                if 'reset_state_file' in initial:
                    state_path=a.inputs/str(initial['reset_state_file'])
                    if hashlib.sha256(state_path.read_bytes()).hexdigest()!=str(initial['reset_state_sha256']):raise RuntimeError('Reset state hash mismatch')
                    state=json.loads(state_path.read_text())
                env,task,obs=cached_reset.reset_to_cached_scene(a.task,seed,'none',initial,a.output/'reset_attempts.jsonl',state=state)
                try:
                    instruction=tokenizer([str(initial['instruction'])]).cuda()
                    guide=None
                    if not a.blank:
                        xyz,colors=path_tokens(np.asarray(plan['values']))
                        guide=(torch.from_numpy(xyz[None]).cuda(),torch.from_numpy(colors[None]).cuda())
                    history=deque([obs.gripper_pose.copy()]*3,maxlen=3);actions=deque();errors=[];trace=[];started=time.time()
                    for step in range(a.max_actions):
                        if not actions:
                            rgb,_,_,pcd=observations(obs)
                            rgb=np.stack((rgb[...,:3],rgb[...,3:]),0).transpose(0,3,1,2)
                            with torch.inference_mode():
                                prediction=model(None,torch.zeros((1,20,1),dtype=torch.bool,device='cuda'),
                                    torch.from_numpy(rgb[None]).cuda().float()/255,None,
                                    torch.from_numpy(pcd.transpose(0,3,1,2)[None]).cuda(),instruction,
                                    torch.from_numpy(np.stack(history)[None,:,None].astype(np.float32)).cuda(),
                                    guidance=guide,run_inference=True)[0,:4,0].cpu().numpy()
                            actions.extend(prediction)
                        action=actions.popleft().astype(np.float64);action[-1]=float(action[-1]>.5)
                        if not np.isfinite(action).all():raise RuntimeError('Nonfinite model action')
                        action[3:7]/=max(np.linalg.norm(action[3:7]),1e-8);trace.append(action.tolist())
                        try:obs,_,terminate=task.step(action)
                        except Exception as error:
                            from rlbench.backend.exceptions import InvalidActionError
                            from pyrep.errors import IKError
                            if not isinstance(error,(InvalidActionError,IKError)):raise
                            errors.append(dict(step=step,error=repr(error)));actions.clear();obs=task.get_observation();terminate=False
                        history.append(obs.gripper_pose.copy())
                        if task._task.success()[0]:record['success']=True;break
                        if terminate or len(errors)>=10:break
                    record.update(status='evaluated',actions=step+1,action_errors=errors,seconds=time.time()-started)
                    np.savez_compressed(a.output/f'{seed:06d}_trace.npz',actions=np.asarray(trace))
                finally:env.shutdown()
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2));tmp.replace(dest)
            print(json.dumps(record),flush=True)
    rows=[json.loads((a.output/f'{s:06d}.json').read_text()) for s in range(a.start,a.start+a.count)]
    n=len(rows);k=sum(r['success'] for r in rows);z=1.96;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    summary=dict(task=a.task,successes=k,episodes=n,success_rate=p,wilson95=[center-half,center+half],
                 checkpoint_sha256=digest,blank=a.blank,perturbation='none',model='reconstructed_3dfa_hamster')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':main()
