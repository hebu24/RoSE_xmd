"""Frozen-checkpoint, matched-source evaluation with causal per-step STPM and BiCE."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/rebuttal_progress_20261108'))
from common import task_paths, selected_episodes, seed_of, TASKS
from metrics import score, summarize


def atomic_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


class StreamingProgress:
    """Cache only frozen per-frame CLIP features; preserve native STPM preprocessing."""
    def __init__(self, encoder, obs_horizon, nobs, gap):
        import torch
        self.encoder, self.obs_horizon, self.nobs, self.gap = encoder, obs_horizon, nobs, gap
        self.features, self.states = [], []
        self.torch = torch

    def add(self, obs, frame=-1):
        from utils.stpm_utils import _build_stpm_rgb_frame, _prepare_rollout_state_for_stpm
        torch, e = self.torch, self.encoder
        b = obs['state'].shape[0]
        cams = len(e.camera_names)
        rgb = torch.stack([_build_stpm_rgb_frame(obs['rgb'][i, frame], cams) for i in range(b)])[:,None]
        rgb, _ = e._prepare_rgb(rgb)
        rgb = rgb.permute(2,0,1,3,4,5).reshape(cams*b,3,rgb.shape[-2],rgb.shape[-1])
        feats = e.clip_encoder.encode_image(rgb).view(cams,b,-1).permute(1,0,2)
        states = torch.stack([_prepare_rollout_state_for_stpm(obs['state'][i,frame],e) for i in range(b)])
        states = e.state_normalizer.normalize(states[:,None])[:,0]
        if e.cfg.model.no_state:
            states = torch.zeros_like(states)
        self.features.append(feats)
        self.states.append(states)

    def reset(self, obs):
        self.features, self.states = [], []
        for frame in range(self.obs_horizon):
            self.add(obs, frame)
        self.lang = self.encoder.clip_encoder.encode_text(self.encoder._normalize_tasks(None, len(obs['state'])))

    def predict(self):
        from utils.stpm_utils import _sample_stpm_history_indices
        torch, e = self.torch, self.encoder
        ids = _sample_stpm_history_indices(len(self.features)-1,len(self.features),self.nobs,self.gap)
        feats = torch.stack([self.features[i] for i in ids], dim=2)
        states = torch.stack([self.states[i] for i in ids], dim=1)
        lengths = torch.full((states.shape[0],),len(ids),device=e.device,dtype=torch.long)
        return e.reward_model(feats,self.lang,states,lengths)[:,-1].reshape(-1,1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--method', choices=['ip','stc','repaint'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sources', type=int, default=50)
    p.add_argument('--envs', type=int, default=25)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if not a.smoke and a.sources != 50:
        raise ValueError('Formal evaluation requires exactly 50 sources per mask')
    import numpy as np
    import torch
    import h5py
    from omegaconf import OmegaConf
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    torch.backends.cudnn.deterministic = True
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    from run_eval import setup_imports
    mam = setup_imports()
    sys.path.insert(0,str(ROOT/'scripts/dit_stc_20261102/source'))
    from utils.make_env import make_eval_envs
    from utils.denormalize_utils import load_action_denorm_stats
    from utils.control_error_utils import normalize_rollout_actions
    from utils.progress_utils import augment_mas_with_progress, augment_mask_with_progress
    from utils.stpm_utils import (prepare_batched_rollout_obs, build_dual_mas_window_condition_batch,
                                 init_env_histories_from_reset_obs, append_latest_rollout_frame,
                                 predict_current_progress_from_histories)
    from utils.inpainting_utils import build_current_inpaint_mas_mask, sample_inpaint_action_chunk
    from evaluate.evaluate_mam import _extract_final_episode_records
    work, protocol, ip_checkpoint = task_paths(a.task)
    ip_args = mam.Args(**json.loads(protocol.read_text())['args'])
    ip_args.long_window_horizon = ip_args.long_window_backward_length + ip_args.long_window_forward_length
    device = torch.device('cuda')
    mam.device = device
    if a.method == 'ip':
        module, args, checkpoint = mam, ip_args, ip_checkpoint
    else:
        base_method = 'stc' if a.method=='stc' else 'dit'
        module = load_module('bice_'+base_method, ROOT/f'scripts/dit_stc_20261102/source/train_{"stc" if a.method=="stc" else "dp"}.py')
        run = ROOT/f'outputs/dit_stc_20261102/{a.task}/runs/{base_method}_500_md300k'
        args = module.Args(**json.loads((run/'resolved_args.json').read_text()))
        checkpoint = run/'checkpoints/best_eval_success_once.pt'
        module.device = device
    if args.max_episode_steps != ip_args.max_episode_steps:
        raise ValueError('Mismatched evaluation horizon')
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output/'summary.json').exists():
        print('ALREADY_COMPLETE', a.output, flush=True)
        return
    cfg = OmegaConf.load(work/'stpm/config.yaml')
    cfg.general.state_norm_path = str(work/'stpm/state_norm.json')
    cfg.encoders.vision_ckpt = str(ROOT.parent/'ManiSkill/pretrained/clip-vit-base-patch32')
    OmegaConf.save(cfg,a.output/'stpm_config.yaml')
    stpm_path = work/'stpm/checkpoints/reward_best.pt'
    stpm, nhist, gap = mam.build_eval_stpm_encoder(str(stpm_path),str(a.output/'stpm_config.yaml'),device)
    env_kwargs = dict(control_mode=args.control_mode,reward_mode='sparse',obs_mode='rgb',render_mode='rgb_array',
                      max_episode_steps=args.max_episode_steps,human_render_camera_configs=dict(shader_pack='default'))
    sensor = mam.build_eval_sensor_configs(ip_args,stpm)
    if sensor:
        env_kwargs['sensor_configs'] = sensor
    envs = make_eval_envs(a.task,a.envs,'physx_cpu',env_kwargs,dict(obs_horizon=args.obs_horizon),wrappers=[mam.FlattenRGBDObservationWrapper])
    mam.validate_only_mas_eval_layout(envs,stpm,a.task,env_kwargs)
    ck = torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    weights = ck['ema_agent']
    ref_lo, ref_hi = load_action_denorm_stats(str(work/'data/train.h5'))
    agent = module.Agent(envs,args).to(device)
    agent.set_action_denormalizer(weights.get('action_denorm_min',torch.as_tensor(ref_lo)),
                                  weights.get('action_denorm_max',torch.as_tensor(ref_hi)),device)
    agent.load_state_dict(weights,strict=True)
    agent.action_denorm_dims = len(agent.action_denorm_min)
    if a.method == 'repaint':
        agent.obs_conditioning = agent.encode_obs
    agent.eval()
    iteration = int(ck.get('iteration',ck.get('global_step',-1)))
    del ck, weights
    chosen = selected_episodes(a.task,a.sources)
    sources = [int(e['source_episode_id']) for e in chosen]
    metadata = json.loads((work/'data/eval.json').read_text())['episodes']
    slots = sorted(set(e['mask_type_slot'] for e in metadata))
    assert len(slots)==5
    selection = []
    lookup = {(int(e['source_episode_id']),e['mask_type_slot']):e for e in metadata}
    with h5py.File(work/'data/eval.h5','r') as h5:
        for slot in slots:
            for source in sources:
                e = lookup[(source,slot)]
                group = h5[f"traj_{e['episode_id']}"]
                length = len(group['actions'])
                values = augment_mas_with_progress(torch.tensor(group['mas'][()],device=device,dtype=torch.float32),length)
                mask = augment_mask_with_progress(torch.tensor(group['mask'][()],device=device,dtype=torch.float32),length,mas_t=values)
                mapped = values.clone()
                # Convert reference units to policy units for RePaint; scoring always uses shared reference units.
                if a.method=='repaint':
                    d = len(ref_lo)
                    physical = values[:,:7].clone()
                    lo = torch.as_tensor(ref_lo,device=device); hi = torch.as_tensor(ref_hi,device=device)
                    physical[:,:d] = lo+.5*(physical[:,:d]+1)*(hi-lo)
                    policy_span = agent.action_denorm_max-agent.action_denorm_min
                    policy_span = torch.where(policy_span>1e-6,policy_span,torch.ones_like(policy_span))
                    mapped[:,:len(policy_span)] = 2*(physical[:,:len(policy_span)]-agent.action_denorm_min)/policy_span-1
                entry = dict(meta=e,values=values,mask=mask,condition=mapped,length=length)
                if a.method=='stc':
                    entry['subgoal'] = module.build_subgoal_flat(values.cpu().numpy(),args.subgoal_dim//7,7,device)
                selection.append(entry)
    manifest = dict(task=a.task,method=a.method,sources_per_mask=a.sources,mask_slots=slots,total=len(selection),
                    smoke=bool(a.smoke),action_min=np.asarray(ref_lo).tolist(),action_max=np.asarray(ref_hi).tolist(),
                    evaluator_sha256=sha256(Path(__file__)),metric_sha256=sha256(Path(__file__).with_name('metrics.py')),
                    gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
                    iteration=iteration,stpm_checkpoint=str(stpm_path),stpm_sha256=sha256(stpm_path),source_ids=sources,
                    max_episode_steps=args.max_episode_steps,num_envs=a.envs,seed=1,
                    progress='Causal pre-action STPM prediction at every control step; frozen CLIP frame cache',
                    normalization='All methods scored in IP reference training min/max units; RMS(diff/2); no clipping',
                    ce='ce_l2 is paper formula; ce_legacy additionally divides each constraint L2 by known dimension count',
                    differences=['STC retains original flattened full-trajectory conditioning; no explicit mask/window or progress input',
                                 'RePaint uses frozen baseline DiT, jump_length=0, num_resample=0; not learned IP weights'],
                    selected=[dict(episode_id=x['meta']['episode_id'],source_id=x['meta']['source_episode_id'],
                                   slot=x['meta']['mask_type_slot'],seed=seed_of(x['meta'])) for x in selection])
    atomic_json(a.output/'manifest.json',manifest)
    started = time.monotonic()
    all_results = []
    parity_errors = []
    with torch.inference_mode():
        for batch_start in range(0,len(selection),a.envs):
            batch = selection[batch_start:batch_start+a.envs]
            if len(batch)!=a.envs:
                raise ValueError('Evaluation batch must divide sources per mask exactly')
            batch_dir = a.output/f'batch_{batch_start:04d}'
            if (batch_dir/'episodes.json').exists():
                all_results.extend(json.loads((batch_dir/'episodes.json').read_text()))
                continue
            batch_dir.mkdir(exist_ok=True)
            random.seed(1+batch_start);np.random.seed(1+batch_start);torch.manual_seed(1+batch_start)
            seeds = [seed_of(x['meta']) for x in batch]
            raw, _ = envs.reset(seed=seeds)
            obs = prepare_batched_rollout_obs(raw,device,args.obs_horizon)
            stream = StreamingProgress(stpm,args.obs_horizon,nhist,gap)
            stream.reset(obs)
            histories = init_env_histories_from_reset_obs(obs,args.obs_horizon)
            acts, progresses, states = [], [], []
            traj_ids = torch.arange(a.envs,device=device)
            mas = [x['condition'] for x in batch]
            masks = [x['mask'] for x in batch]
            lengths = [x['length'] for x in batch]
            step, action_idx, action_seq = 0, 0, None
            while step < args.max_episode_steps:
                q = stream.predict()
                if step in (0,8) and batch_start==0:
                    native = predict_current_progress_from_histories(histories=histories,
                        step_ptr=torch.full((a.envs,),step,device=device,dtype=torch.long),obs_horizon=args.obs_horizon,
                        stpm_encoder=stpm,stpm_n_obs_steps=nhist,stpm_frame_gap=gap,
                        target_device=device,target_dtype=obs['state'].dtype)
                    error = float((q-native).abs().max())
                    parity_errors.append(dict(step=step,max_abs_error=error))
                    if error > 1e-4:
                        raise ValueError(f'Cached/native STPM mismatch: {error}')
                if action_seq is None or action_idx==action_seq.shape[1]:
                    policy_obs = dict(obs)
                    if a.method=='ip':
                        for content,prefix in [(mas,''),(masks,'_mask')]:
                            cond = build_dual_mas_window_condition_batch(content,lengths,traj_ids,q,
                                args.obs_horizon,ip_args.long_window_horizon,ip_args.short_window_horizon,
                                device,obs['state'].dtype,long_window_backward_length=ip_args.long_window_backward_length,
                                long_window_forward_length=ip_args.long_window_forward_length)
                            policy_obs['mas_long_window'+prefix]=cond['mas_long_window']
                            policy_obs['mas_short_window'+prefix]=cond['mas_short_window']
                    if a.method=='stc':
                        policy_obs['subgoal']=torch.stack([x['subgoal'] for x in batch])[:,None].repeat(1,args.obs_horizon,1)
                    if a.method=='repaint':
                        values,visible = build_current_inpaint_mas_mask(mas,masks,traj_ids,q,agent.pred_horizon,device,obs['state'].dtype)
                        action_seq = sample_inpaint_action_chunk(agent,policy_obs,values,visible,0,0)
                    else:
                        action_seq = agent.get_action(policy_obs)
                    action_seq = action_seq.cpu().numpy()
                    action_idx=0
                progresses.append(q[:,0].cpu().numpy().copy())
                states.append(obs['state'][:,-1].cpu().numpy().copy())
                acts.append(action_seq[:,action_idx].copy())
                raw,rew,terminated,truncated,info = envs.step(action_seq[:,action_idx])
                step+=1; action_idx+=1
                if np.asarray(truncated).any():
                    assert np.asarray(truncated).all() and step==args.max_episode_steps
                    break
                obs=prepare_batched_rollout_obs(raw,device,args.obs_horizon)
                stream.add(obs)
                if batch_start==0 and step<=8:
                    append_latest_rollout_frame(histories,obs)
            final = _extract_final_episode_records(info,a.envs)
            assert len(final)==a.envs and len(acts)==args.max_episode_steps
            actions = np.stack(acts,axis=1); progress = np.stack(progresses,axis=1); state=np.stack(states,axis=1)
            results=[]
            for i,(item,end) in enumerate(zip(batch,final)):
                norm=normalize_rollout_actions(actions[i],ref_lo,ref_hi)
                ref=item['values'].cpu().numpy(); mask=item['mask'].cpu().numpy()
                metrics=score(norm,progress[i],ref,mask)
                result=dict(task=a.task,method=a.method,slot=item['meta']['mask_type_slot'],
                    source_id=int(item['meta']['source_episode_id']),episode_id=int(item['meta']['episode_id']),
                    reset_seed=seeds[i],success_once=bool(np.asarray(end['success_once']).item()),
                    success_at_end=bool(np.asarray(end['success_at_end']).item()),steps=step,**metrics)
                results.append(result)
                np.savez_compressed(batch_dir/f'source_{result["source_id"]}.npz',actions=actions[i],
                    actions_norm=norm,progress=progress[i],state=state[i],reference=ref,mask=mask)
            atomic_json(batch_dir/'episodes.json',results)
            all_results.extend(results)
            status=dict(task=a.task,method=a.method,completed=len(all_results),total=len(selection),
                        elapsed_seconds=time.monotonic()-started,parity_checks=parity_errors)
            atomic_json(a.output/'status.json',status)
            print(json.dumps(status),flush=True)
    assert len(all_results)==len(selection)
    summaries={slot:summarize([x for x in all_results if x['slot']==slot]) for slot in slots}
    assert all(x['episodes']==a.sources for x in summaries.values())
    atomic_json(a.output/'summary.json',dict(manifest=manifest,by_mask=summaries,overall=summarize(all_results),
                elapsed_seconds=time.monotonic()-started,parity_checks=parity_errors))
    envs.close()
    print('COMPLETE',a.task,a.method,flush=True)


if __name__=='__main__':
    main()
