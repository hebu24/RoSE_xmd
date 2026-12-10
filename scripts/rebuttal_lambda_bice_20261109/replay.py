"""Add causal STPM BiCE by replaying immutable saved clean-reference actions."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/rebuttal_progress_20261108'))
from common import TASKS, task_paths, selected_episodes, seed_of
from run_eval import setup_imports
sys.path.insert(0,str(ROOT/'scripts/rebuttal_bice_20261108'))
from run_eval_bice import StreamingProgress, atomic_json, sha256
from metrics import score, summarize


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--envs',type=int,default=25)
    a=p.parse_args()
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    torch.set_num_threads(4);torch.set_num_interop_threads(2)
    torch.backends.cudnn.deterministic=True
    random.seed(1);np.random.seed(1);torch.manual_seed(1)
    mam=setup_imports()
    from utils.make_env import make_eval_envs
    from utils.control_error_utils import normalize_rollout_actions
    from utils.stpm_utils import (prepare_batched_rollout_obs,init_env_histories_from_reset_obs,
                                 append_latest_rollout_frame,predict_current_progress_from_histories)
    from evaluate.evaluate_mam import _extract_final_episode_records
    out=ROOT/'outputs/rebuttal_lambda_bice_20261109'/a.task
    source=ROOT/'outputs/rebuttal_lambda_20261108'/a.task
    out.mkdir(parents=True,exist_ok=True)
    work,protocol,checkpoint=task_paths(a.task)
    args=mam.Args(**json.loads(protocol.read_text())['args'])
    device=torch.device('cuda');mam.device=device
    cfg=OmegaConf.load(work/'stpm/config.yaml')
    cfg.general.state_norm_path=str(work/'stpm/state_norm.json')
    cfg.encoders.vision_ckpt=str(ROOT.parent/'ManiSkill/pretrained/clip-vit-base-patch32')
    OmegaConf.save(cfg,out/'stpm_config.yaml')
    stpm_path=work/'stpm/checkpoints/reward_best.pt'
    stpm,nhist,gap=mam.build_eval_stpm_encoder(str(stpm_path),str(out/'stpm_config.yaml'),device)
    kwargs=dict(control_mode=args.control_mode,reward_mode='sparse',obs_mode='rgb',render_mode='rgb_array',
                max_episode_steps=args.max_episode_steps,human_render_camera_configs=dict(shader_pack='default'))
    sensor=mam.build_eval_sensor_configs(args,stpm)
    if sensor:kwargs['sensor_configs']=sensor
    envs=make_eval_envs(a.task,a.envs,'physx_cpu',kwargs,dict(obs_horizon=args.obs_horizon),
                       wrappers=[mam.FlattenRGBDObservationWrapper])
    mam.validate_only_mas_eval_layout(envs,stpm,a.task,kwargs)
    selected=selected_episodes(a.task,50)
    source_ids=[int(e['source_episode_id']) for e in selected]
    seeds=[seed_of(e) for e in selected]
    assert 50%a.envs==0
    manifest=dict(task=a.task,condition='clean',episodes_per_group=50,envs=a.envs,
                  progress='Causal pre-action STPM at every replayed action; no interpolation',
                  provenance='Replay original saved action commands from original reset seeds; original observations were not saved',
                  stpm_checkpoint=str(stpm_path),stpm_sha256=sha256(stpm_path),
                  replay_sha256=sha256(Path(__file__)),metric_sha256=sha256(ROOT/'scripts/rebuttal_bice_20261108/metrics.py'),
                  gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),source_ids=source_ids,reset_seeds=seeds)
    atomic_json(out/'manifest.json',manifest)
    started=time.monotonic()
    for strength in [0,.25,.5,.75,1]:
        name=f'clean_lambda_{strength:.2f}'
        destination=out/name;destination.mkdir(exist_ok=True)
        if (destination/'summary.json').exists():continue
        original=json.loads((source/(name+'.json')).read_text())
        by_id={e['source_episode_id']:e for e in original['per_episode']}
        assert set(by_id)==set(source_ids)
        all_rows=[];parity=[]
        with torch.inference_mode():
            for start in range(0,50,a.envs):
                batch_path=destination/f'batch_{start:04d}.json'
                if batch_path.exists():
                    all_rows.extend(json.loads(batch_path.read_text()));continue
                ids=source_ids[start:start+a.envs];reset_seeds=seeds[start:start+a.envs]
                traces=[];hashes=[]
                for sid,seed in zip(ids,reset_seeds):
                    assert by_id[sid]['reset_seed']==seed
                    path=source/name/f'source_{sid}.npz'
                    with np.load(path) as arrays:traces.append({k:arrays[k].copy() for k in arrays.files})
                    hashes.append(sha256(path))
                commands=np.stack([x['actions'] for x in traces])
                assert commands.shape==(a.envs,args.max_episode_steps,7)
                random.seed(1);np.random.seed(1);torch.manual_seed(1)
                raw,_=envs.reset(seed=reset_seeds)
                obs=prepare_batched_rollout_obs(raw,device,args.obs_horizon)
                stream=StreamingProgress(stpm,args.obs_horizon,nhist,gap);stream.reset(obs)
                histories=init_env_histories_from_reset_obs(obs,args.obs_horizon)
                progresses=[];states=[]
                for step in range(args.max_episode_steps):
                    q=stream.predict()
                    if start==0 and step in [0,8]:
                        native=predict_current_progress_from_histories(histories=histories,
                            step_ptr=torch.full((a.envs,),step,device=device,dtype=torch.long),
                            obs_horizon=args.obs_horizon,stpm_encoder=stpm,stpm_n_obs_steps=nhist,
                            stpm_frame_gap=gap,target_device=device,target_dtype=obs['state'].dtype)
                        error=float((q-native).abs().max());parity.append(dict(step=step,max_abs_error=error))
                        assert error<1e-4,error
                    progresses.append(q[:,0].cpu().numpy().copy())
                    states.append(obs['state'][:,-1].cpu().numpy().copy())
                    raw,_,terminated,truncated,info=envs.step(commands[:,step])
                    if np.asarray(truncated).any():
                        assert np.asarray(truncated).all() and step==args.max_episode_steps-1
                        break
                    obs=prepare_batched_rollout_obs(raw,device,args.obs_horizon);stream.add(obs)
                    if start==0 and step<8:append_latest_rollout_frame(histories,obs)
                final=_extract_final_episode_records(info,a.envs)
                progress=np.stack(progresses,axis=1);state=np.stack(states,axis=1)
                assert progress.shape==(a.envs,args.max_episode_steps)
                rows=[]
                for i,(sid,seed,trace,end) in enumerate(zip(ids,reset_seeds,traces,final)):
                    normalized=normalize_rollout_actions(trace['actions'],trace['action_min'],trace['action_max'])
                    metrics=score(normalized,progress[i],trace['reference'],trace['mask'])
                    assert abs(metrics['ce_l2']-by_id[sid]['point_error_raw_mean'])<1e-6
                    row=dict(task=a.task,condition='clean',strength=strength,source_id=sid,reset_seed=seed,
                             success_once=by_id[sid]['success_once'],success_at_end=by_id[sid]['success_at_end'],
                             replay_success_once=bool(np.asarray(end['success_once']).item()),
                             replay_success_at_end=bool(np.asarray(end['success_at_end']).item()),
                             original_trace_sha256=hashes[i],**metrics)
                    np.savez_compressed(destination/f'source_{sid}.npz',**trace,actions_norm=normalized,
                                        progress=progress[i],replay_state=state[i])
                    rows.append(row)
                atomic_json(batch_path,rows);all_rows.extend(rows)
                status=dict(task=a.task,strength=strength,completed=len(all_rows),total=50,
                            elapsed_seconds=time.monotonic()-started)
                atomic_json(out/'status.json',status);print(json.dumps(status),flush=True)
        assert len(all_rows)==50
        summary=summarize(all_rows)
        summary.update(task=a.task,strength=strength,condition='clean',parity_checks=parity,
                       replay_success_mismatches=[r['source_id'] for r in all_rows if r['success_once']!=r['replay_success_once']],
                       replay_end_mismatches=[r['source_id'] for r in all_rows if r['success_at_end']!=r['replay_success_at_end']],
                       original_summary_sha256=sha256(source/(name+'.json')))
        atomic_json(destination/'episodes.json',all_rows);atomic_json(destination/'summary.json',summary)
        print('RESULT',json.dumps(summary),flush=True)
    envs.close()
    atomic_json(out/'complete.json',dict(task=a.task,episodes=250,state='COMPLETE'))


if __name__=='__main__':main()
