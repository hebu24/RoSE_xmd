import argparse
from collections import deque
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from environment import make_env,pack_observation,TASKS
from geometry import simulator_action,map_window,advance_cursor,policy_state,policy_action,POLICY_ENCODING
from model import ColosseumIP
from attempt_log import attempt_log
from cached_reset import reset_to_cached_scene


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--plans',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start',type=int,default=20000);p.add_argument('--count',type=int,default=50)
    p.add_argument('--max-actions',type=int,default=250);p.add_argument('--execute',type=int,default=4)
    p.add_argument('--diffusion-steps',type=int,default=20);p.add_argument('--perturbation',default='none')
    p.add_argument('--blank',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if ck['config']['action'] not in (POLICY_ENCODING,POLICY_ENCODING+'_continuous'):raise ValueError('Checkpoint action encoding mismatch')
    continuous_rotation=ck['config']['action'].endswith('_continuous')
    policy=ColosseumIP().cuda().eval();policy.load_state_dict(ck['ema'])
    low,high=policy.action_low.cpu().numpy(),policy.action_high.cpu().numpy()
    ck_hash=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    for seed in range(a.start,a.start+a.count):
        dest=a.output/f'{seed:06d}.json'
        if dest.exists():
            old=json.loads(dest.read_text())
            if old['checkpoint_sha256']!=ck_hash:raise ValueError('Different checkpoint in result directory')
            continue
        with attempt_log(a.output,seed,'closed_loop'):
            torch.manual_seed(seed);np.random.seed(seed)
            result=dict(task=a.task,seed=seed,checkpoint_sha256=ck_hash,checkpoint_step=ck['step'],perturbation=a.perturbation,
                        blank=a.blank,diffusion_steps=a.diffusion_steps,max_actions=a.max_actions,success=False)
            plan=json.loads((a.plans/f'{seed:06d}.json').read_text())
            source=a.inputs/f'{seed:06d}.npz'
            if hashlib.sha256(source.read_bytes()).hexdigest()!=plan['input_sha256']:raise ValueError('Plan/input mismatch')
            if plan['status']!='ok' and not a.blank:
                result.update(status='invalid_plan',actions=0)
            else:
                initial=np.load(source)
                reset_state=None
                result['reset_protocol']=str(initial.get('reset_protocol','seed_only'))
                if 'reset_state_file' in initial:
                    state_path=a.inputs/str(initial['reset_state_file'])
                    if hashlib.sha256(state_path.read_bytes()).hexdigest()!=str(initial['reset_state_sha256']):
                        raise RuntimeError('Reset snapshot hash mismatch')
                    reset_state=json.loads(state_path.read_text())
                if ck['config'].get('renderers')==['nvidia'] and str(initial.get('renderer','unrecorded'))!='nvidia':
                    raise RuntimeError('Evaluation scene renderer differs from the frozen training protocol')
                tic=time.time()
                env,task,obs=reset_to_cached_scene(a.task,seed,a.perturbation,initial,a.output/'reset_attempts.jsonl',state=reset_state)
                try:
                    values=np.asarray(plan.get('values',np.zeros((1,7))),np.float32)
                    mask=np.asarray(plan.get('mask',np.zeros((1,7))),np.float32)
                    if a.blank:mask[:]=0
                    cursor=0;history=deque(maxlen=2);actions=deque();errors=[];trace=[]
                    previous_rotation=None
                    def policy_obs(obs):
                        nonlocal previous_rotation
                        rgb,state,action=pack_observation(obs)
                        state=policy_state(state);action=policy_action(action)
                        if continuous_rotation and previous_rotation is not None:
                            from rotation_continuity import unwrap_near
                            state[3:6]=unwrap_near(state[3:6],previous_rotation)
                            action[3:6]=state[3:6]
                        previous_rotation=state[3:6].copy()
                        return rgb,state,action
                    initial_obs=policy_obs(obs);history.extend([initial_obs,initial_obs])
                    for step in range(a.max_actions):
                        if not actions:
                            windows=[]
                            for _,state,_ in history:
                                cursor=advance_cursor(state[:3],values,cursor,mask,state[6])
                                windows.append(map_window(values,mask,cursor,low,high))
                            rgb=torch.from_numpy(np.stack([x[0] for x in history]).transpose(0,3,1,2)[None]).cuda()
                            state=torch.from_numpy(np.stack([x[1] for x in history])[None]).cuda()
                            window=torch.from_numpy(np.stack(windows)[None]).cuda()
                            chunk=policy.sample(rgb,state,window,a.diffusion_steps)[0,:a.execute].cpu().numpy()
                            actions.extend(chunk)
                        action=actions.popleft();trace.append(action.tolist())
                        try:
                            obs,reward,terminate=task.step(simulator_action(action,relative_rotation=True))
                        except Exception as e:
                            from rlbench.backend.exceptions import InvalidActionError
                            from pyrep.errors import IKError
                            if not isinstance(e,(InvalidActionError,IKError)):raise
                            errors.append(dict(step=step,error=repr(e)));actions.clear()
                            obs=task.get_observation();terminate=False
                        history.append(policy_obs(obs))
                        if task._task.success()[0]:result['success']=True;break
                        if terminate or len(errors)>=10:break
                    result.update(status='evaluated',actions=step+1,action_errors=errors,seconds=time.time()-tic,cursor=cursor)
                    np.savez_compressed(a.output/f'{seed:06d}_trace.npz',actions=np.asarray(trace))
                finally:env.shutdown()
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(dest)
            print(json.dumps(result),flush=True)
    records=[json.loads((a.output/f'{s:06d}.json').read_text()) for s in range(a.start,a.start+a.count)]
    with np.load(a.inputs/f'{a.start:06d}.npz') as first_scene:
        reset_protocol=str(first_scene.get('reset_protocol','seed_only'))
    n=len(records);k=sum(x['success'] for x in records);z=1.96;phat=k/n;den=1+z*z/n
    center=(phat+z*z/(2*n))/den;half=z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/den
    summary=dict(task=a.task,successes=k,episodes=n,success_rate=k/n,wilson95=[center-half,center+half],
                 invalid_plans=sum(x['status']=='invalid_plan' for x in records),checkpoint_sha256=ck_hash,perturbation=a.perturbation,blank=a.blank,
                 reset_protocol=reset_protocol)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
