"""Evaluate ordinary DiT EMA weights with j=0,r=0 RePaint and MAM reference masks."""
import argparse
import copy
import json
import random
from pathlib import Path
import numpy as np
import torch
import train_dp as baseline
import mam_helpers as mam
from evaluate.evaluate_mam import evaluate_mam
from ordered_obs import FlattenRGBDObservationWrapper
from utils.make_env import make_eval_envs
from utils.control_error_utils import load_ce_eval_data, compute_control_error_results_from_rollouts, aggregate_control_error
from utils.load_eval_data_utils import subset_eval_data, infer_eval_reset_seeds_from_demo
from utils.denormalize_utils import load_action_denorm_stats

p=argparse.ArgumentParser()
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--dit-run',type=Path,required=True)
p.add_argument('--mam-work',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--sources',type=int,default=20)
p.add_argument('--plain',action='store_true')
a=p.parse_args()
if a.output.exists(): raise RuntimeError('Refusing existing output '+str(a.output))
a.output.mkdir(parents=True)
random.seed(1);np.random.seed(1);torch.manual_seed(1);torch.backends.cudnn.deterministic=True
device=torch.device('cuda');baseline.device=device
args=baseline.Args(**json.loads((a.dit_run/'resolved_args.json').read_text()))
args.num_eval_envs=1
stpm,nhist,gap=mam.build_eval_stpm_encoder(str(a.mam_work/'stpm/checkpoints/reward_best.pt'),str(a.mam_work/'stpm/config.yaml'),device)
env_kwargs=dict(control_mode=args.control_mode,reward_mode='sparse',obs_mode='rgb',render_mode='rgb_array',
                max_episode_steps=args.max_episode_steps,human_render_camera_configs=dict(shader_pack='default'))
sensor=mam.build_eval_sensor_configs(mam.Args(),stpm)
if sensor:env_kwargs['sensor_configs']=sensor
envs=make_eval_envs(args.env_id,1,'physx_cpu',env_kwargs,dict(obs_horizon=args.obs_horizon),wrappers=[FlattenRGBDObservationWrapper])
mam.validate_only_mas_eval_layout(envs,stpm,args.env_id,env_kwargs)
ck=torch.load(a.checkpoint,map_location=device,weights_only=False)
weights=ck['ema_agent']
agent=baseline.Agent(envs,args).to(device)
agent.set_action_denormalizer(weights['action_denorm_min'],weights['action_denorm_max'],device)
agent.load_state_dict(weights,strict=True)
agent.action_denorm_dims=len(agent.action_denorm_min)
agent.obs_conditioning=agent.encode_obs
del ck
eval_path=a.mam_work/'data/eval.h5'
original=load_ce_eval_data(str(eval_path),device,num_traj=None)
indices=mam.select_source_demo_indices(original['source_episode_ids'],a.sources,1)
original=subset_eval_data(original,indices)
seeds=infer_eval_reset_seeds_from_demo(str(eval_path),metadata_path=str(a.mam_work/'data/eval.json'))
seeds=[seeds[i] for i in indices]
assert len(indices)==a.sources*5
ref_min,ref_max=load_action_denorm_stats(str(a.mam_work/'data/train.h5'))
# Reference H5 and baseline use different normalization statistics. Convert known
# reference values via physical action units, retaining masks and progress.
data=dict(original)
data['mas']=[]
for values,mask in zip(original['mas'],original['mas_mask']):
    mapped=values.clone()
    raw=values[:,:args.action_dim].clone()
    d=len(ref_min)
    low=torch.as_tensor(ref_min,device=device,dtype=raw.dtype)
    high=torch.as_tensor(ref_max,device=device,dtype=raw.dtype)
    raw[:,:d]=low+0.5*(raw[:,:d]+1)*(high-low)
    low=agent.action_denorm_min;span=agent.action_denorm_max-low
    span=torch.where(span>1e-6,span,torch.ones_like(span))
    normalized=2*(raw-low)/span-1
    mapped[:,:args.action_dim]=torch.where(mask[:,:args.action_dim]>0.5,normalized,torch.zeros_like(normalized))
    data['mas'].append(mapped)
torch.manual_seed(1)
metrics,by_type,by_slot,rollouts=evaluate_mam(len(indices),agent,envs,device,'physx_cpu',
    eval_mas_window_data=data,obs_horizon=args.obs_horizon,long_window_horizon=0,short_window_horizon=0,
    long_window_backward_length=0,long_window_forward_length=0,
    stpm_encoder=stpm,stpm_n_obs_steps=nhist,stpm_frame_gap=gap,reset_seeds=seeds,
    return_rollout_records=True,inpainting=not a.plain)
ce=compute_control_error_results_from_rollouts(original,rollouts,ref_min,ref_max)
summary=aggregate_control_error(ce)
summary_l2=aggregate_control_error([dict(r,ce_traj=r['point_error_raw_mean']) for r in ce])
result={'checkpoint':str(a.checkpoint),'mode':'plain' if a.plain else 'repaint','jump_length':0,'num_resample':0,
        'sources':a.sources,'episodes':len(indices),'seed':1,
        'metrics':{k:float(np.mean(v)) for k,v in metrics.items()},'ce':summary,'ce_l2':summary_l2,
        'by_mask_slot':{slot:{k:float(v) for k,v in row.items()} for slot,row in by_slot.items()},
        'source_indices':indices,'reset_seeds':seeds,'normalization':'reference -> physical units -> baseline normalization; CE uses original reference normalization'}
result['ce_by_mask_slot']={}
slots=original['mask_type_slots'];demo_ids=original['demo_local_indices']
for slot in sorted(set(slots)):
    ids={int(demo_ids[i]) for i,x in enumerate(slots) if x==slot}
    result['ce_by_mask_slot'][slot]=aggregate_control_error([r for r in ce if r['demo_local_idx'] in ids])
(a.output/'metrics.json').write_text(json.dumps(result,indent=2))
(a.output/'per_episode_ce.json').write_text(json.dumps(ce,indent=2))
envs.close()
print(json.dumps({'metrics':result['metrics'],'ce':summary}),flush=True)
