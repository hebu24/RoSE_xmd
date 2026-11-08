"""Frozen IP evaluation: ordered reference-label errors, STPM errors, Astra guidance."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

from common import ROOT, TASKS, task_paths, selected_episodes, seed_of

def setup_imports():
    paths = [ROOT/'scripts/maniskill_paper_suite_20261102/dependencies',
             ROOT/'scripts/ip_pick_debug_20261101/source',
             ROOT/'scripts/ip_pick_md20261028', ROOT.parent/'ManiSkill']
    sys.path[:0] = [str(x) for x in paths]
    os.environ['IP_FIXED_STPM_LAYOUT'] = '1'
    spec = importlib.util.spec_from_file_location('frozen_mam', ROOT/'scripts/ip_pick_debug_20261101/source/train_mam.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def strictly_ordered(values):
    """Sort perturbed timestamps only; leave keypoint values in their original order."""
    import numpy as np
    k = len(values)
    eps = 1e-5
    result = np.sort(np.clip(values, 0, 1))
    # Separate ties from clipping, retaining [0,1] and original keypoint ordering.
    result = np.maximum.accumulate(result - eps*np.arange(k)) + eps*np.arange(k)
    result = np.minimum(result, 1-eps*np.arange(k-1,-1,-1))
    assert np.all(np.diff(result)>0) and result[0]>=0 and result[-1]<=1
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--envs', type=int, default=10)
    p.add_argument('--episodes', type=int, default=50)
    p.add_argument('--conditions', nargs='+', default=['clean','reference:.02','reference:.05','reference:.1','reference:.2','stpm:.02','stpm:.05','stpm:.1','stpm:.2'])
    p.add_argument('--astra', type=Path)
    a = p.parse_args()
    import numpy as np
    import torch
    from h5py import File
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    mam = setup_imports()
    from evaluate import evaluate_mam as ev
    from utils.make_env import make_eval_envs
    from utils.progress_utils import augment_mas_with_progress, augment_mask_with_progress
    from utils.denormalize_utils import load_action_denorm_stats

    a.output.mkdir(parents=True, exist_ok=True)
    work, protocol, checkpoint = task_paths(a.task)
    rawargs = json.loads(protocol.read_text())['args']
    args = mam.Args(**rawargs)
    args.long_window_horizon = args.long_window_backward_length + args.long_window_forward_length
    args.num_eval_envs = a.envs
    args.capture_video = False
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda')
    mam.device = device
    from omegaconf import OmegaConf
    stpm_config=OmegaConf.load(work/'stpm/config.yaml')
    stpm_config.general.state_norm_path=str(work/'stpm/state_norm.json')
    stpm_config.encoders.vision_ckpt=str(ROOT.parent/'ManiSkill/pretrained/clip-vit-base-patch32')
    config_copy=a.output/'stpm_config.yaml'
    OmegaConf.save(stpm_config, config_copy)
    stpm, nhist, gap = mam.build_eval_stpm_encoder(str(work/'stpm/checkpoints/reward_best.pt'), str(config_copy), device)
    env_kwargs = dict(control_mode=args.control_mode,reward_mode='sparse',obs_mode='rgb',render_mode='rgb_array',
                      max_episode_steps=args.max_episode_steps,human_render_camera_configs=dict(shader_pack='default'))
    sensor = mam.build_eval_sensor_configs(args, stpm)
    if sensor:
        env_kwargs['sensor_configs'] = sensor
    envs = make_eval_envs(a.task,a.envs,'physx_cpu',env_kwargs,dict(obs_horizon=args.obs_horizon),wrappers=[mam.FlattenRGBDObservationWrapper])
    mam.validate_only_mas_eval_layout(envs,stpm,a.task,env_kwargs)
    ck = torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    agent = mam.Agent(envs,args).to(device)
    agent.load_state_dict(ck['ema_agent'],strict=True)
    iteration = int(ck['iteration'])
    del ck
    lo, hi = load_action_denorm_stats(str(work/'data/train.h5'))
    agent.set_action_denormalizer(lo,hi,device)
    agent.eval()
    episodes = selected_episodes(a.task,a.episodes)
    seeds = [seed_of(x) for x in episodes]
    data = {k:[] for k in ['mas','mas_mask','traj_lengths','mask_types','mask_type_slots','source_episode_ids','demo_local_indices']}
    with File(work/'data/eval.h5','r') as h5:
        for episode in episodes:
            i = int(episode['episode_id']); group = h5[f'traj_{i}']
            length = group['actions'].shape[0]
            assert length == episode['elapsed_steps']
            values = torch.as_tensor(group['mas'][()],device=device,dtype=torch.float32)
            mask = torch.as_tensor(group['mask'][()],device=device,dtype=torch.float32)
            values = augment_mas_with_progress(values,length)
            mask = augment_mask_with_progress(mask,length,mas_t=values)
            visible = mask[:,:3].any(dim=1)
            assert int(visible.sum()) == int(.2*length)
            assert not mask[:,3:7].any() and (mask[visible,:3]==1).all()
            for k,v in dict(mas=values,mas_mask=mask,traj_lengths=length,mask_types='3D_points',mask_type_slots='3D_points#1',
                            source_episode_ids=int(episode['source_episode_id']),demo_local_indices=i).items():
                data[k].append(v)
    (a.output/'selection.json').write_text(json.dumps(dict(task=a.task,checkpoint=str(checkpoint),iteration=iteration,
         envs=a.envs,episodes=a.episodes,mask='3D_points@0.2',seed=1,source_ids=data['source_episode_ids'],reset_seeds=seeds,
         conditions=a.conditions,noise_seed=20261108,reference_noise='Gaussian draws followed by timestamp sorting and tie separation; keypoint spatial values/order/count unchanged; actual perturbations recorded.',
         stpm_noise='Independent Gaussian added to predicted progress at each action chunk; clipped [0,1]; reference unchanged.'),indent=2))
    astra_refs = {}
    if a.astra:
        bundle=json.loads(a.astra.read_text())
        astra_refs={(x['env_id'],x['source_id']):x for x in bundle['references']}
    original_predict = ev.predict_current_progress_from_histories
    original_batch = ev.evaluate_mas_window
    for condition in a.conditions:
        name = condition.replace(':','_')
        destination = a.output/(name+'.json')
        if destination.exists():
            print('SKIP_COMPLETED',condition,flush=True)
            continue
        mode, _, strength = condition.partition(':')
        sigma = float(strength or 0)
        conditioned = dict(data,mas=[x.clone() for x in data['mas']],mas_mask=[x.clone() for x in data['mas_mask']])
        reference_audit=[]
        if mode == 'reference':
            for i,(values,mask) in enumerate(zip(conditioned['mas'],conditioned['mas_mask'])):
                visible = torch.nonzero(mask[:,:3].any(dim=1)).flatten().cpu().numpy()
                old = values[visible,-1].cpu().numpy().astype(float)
                rng=np.random.default_rng(20261108+data['source_episode_ids'][i])
                draws=rng.normal(0,sigma,len(old))
                new=strictly_ordered(old+draws)
                support_x=old.copy(); support_y=new.copy()
                if old[0]>0:
                    support_x=np.r_[0,support_x]; support_y=np.r_[0,support_y]
                if old[-1]<1:
                    support_x=np.r_[support_x,1]; support_y=np.r_[support_y,1]
                timeline=np.interp(values[:,-1].cpu().numpy(),support_x,support_y)
                values[:,-1]=torch.as_tensor(timeline,device=device,dtype=values.dtype)
                mask[:,-1]=values[:,-1]
                assert torch.equal(values[:,:7],data['mas'][i][:,:7]) and torch.equal(mask[:,:7],data['mas_mask'][i][:,:7])
                reference_audit.append(dict(source_id=data['source_episode_ids'][i],old=old.tolist(),gaussian_draws=draws.tolist(),used=new.tolist()))
        elif mode == 'astra':
            for i,(values,mask) in enumerate(zip(conditioned['mas'],conditioned['mas_mask'])):
                ref=astra_refs[(a.task,data['source_episode_ids'][i])]
                length=data['traj_lengths'][i]
                keypoints=ref['keypoints']
                assert len(keypoints)==int(.2*length) and ref['reset_seed']==seeds[i]
                rows=np.asarray([x['reference_row'] for x in keypoints],dtype=int)
                assert len(set(rows))==len(rows) and rows.min()>=0 and rows.max()<length
                xyz=np.asarray([x['xyz'] for x in keypoints])
                norm=2*(xyz-np.asarray(lo[:3]))/(np.asarray(hi[:3])-np.asarray(lo[:3]))-1
                values[:,:7]=0;mask[:,:7]=0
                values[rows,:3]=torch.as_tensor(norm,device=device,dtype=values.dtype)
                mask[rows,:3]=1
                timeline=np.interp(np.arange(length),rows,[x['progress'] for x in keypoints])
                values[:,-1]=torch.as_tensor(timeline,device=device,dtype=values.dtype);mask[:,-1]=values[:,-1]
                reference_audit.append(dict(source_id=data['source_episode_ids'][i],reference=ref))
        elif mode not in ['clean','stpm']:
            raise ValueError(mode)
        noise_rng=np.random.default_rng(20261108)
        stpm_audit=[]
        def predict(**kwargs):
            predicted=original_predict(**kwargs)
            if mode!='stpm':
                return predicted
            noise=torch.as_tensor(noise_rng.normal(0,sigma,tuple(predicted.shape)),device=predicted.device,dtype=predicted.dtype)
            used=(predicted+noise).clamp(0,1)
            stpm_audit.append(dict(step=kwargs['step_ptr'].cpu().tolist(),predicted=predicted.cpu().flatten().tolist(),used=used.cpu().flatten().tolist()))
            return used
        ev.predict_current_progress_from_histories=predict
        completed=[0]
        started=time.monotonic()
        def batch(*bargs,**kwargs):
            result=original_batch(*bargs,**kwargs)
            completed[0]+=int(bargs[0] if bargs else kwargs['n'])
            state=dict(task=a.task,condition=condition,completed=completed[0],total=a.episodes,elapsed_seconds=time.monotonic()-started)
            (a.output/'status.json').write_text(json.dumps(state))
            print(json.dumps(state),flush=True)
            return result
        ev.evaluate_mas_window=batch
        random.seed(1);np.random.seed(1);torch.manual_seed(1);torch.cuda.manual_seed_all(1)
        with torch.inference_mode():
            metrics,by_type,by_slot=ev.evaluate_mam(a.episodes,agent,envs,device,'physx_cpu',conditioned,
                obs_horizon=args.obs_horizon,long_window_horizon=args.long_window_horizon,short_window_horizon=args.short_window_horizon,
                long_window_backward_length=args.long_window_backward_length,long_window_forward_length=args.long_window_forward_length,
                stpm_encoder=stpm,stpm_n_obs_steps=nhist,stpm_frame_gap=gap,reset_seeds=seeds,
                inpainting=False,progress_bar=False)
        successes=[bool(x) for x in metrics['success_once']]
        assert len(successes)==a.episodes
        result=dict(task=a.task,condition=condition,sigma=sigma,episodes=a.episodes,success_count=sum(successes),
                    success_rate=sum(successes)/a.episodes,success_at_end=float(np.mean(metrics['success_at_end'])),
                    elapsed_seconds=time.monotonic()-started,num_envs=a.envs,checkpoint=str(checkpoint),iteration=iteration,
                    per_episode=[dict(source_id=s,reset_seed=seed,success=success) for s,seed,success in zip(data['source_episode_ids'],seeds,successes)])
        destination.write_text(json.dumps(result,indent=2))
        (a.output/(name+'_noise.json')).write_text(json.dumps(dict(reference=reference_audit,stpm=stpm_audit)))
        print('RESULT',json.dumps(result),flush=True)
        ev.evaluate_mas_window=original_batch
    ev.predict_current_progress_from_histories=original_predict
    envs.close()

if __name__=='__main__':
    main()
