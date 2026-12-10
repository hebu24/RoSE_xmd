"""Shared RGB-D demonstrations for RoSE and the independently reproduced 3DFA."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import bootstrap
import h5py
import numpy as np
from PIL import Image
from environment import make_env, pack_observation, TASKS
from geometry import simulator_action


def enable_depth(task):
    cfg = task._scene._obs_config
    for name in ('front_camera', 'wrist_camera'):
        camera = getattr(cfg, name)
        camera.depth = camera.point_cloud = True
        camera.depth_in_meters = True


def observations(obs):
    rgb, state, action = pack_observation(obs)
    # Match RGB128 pixel centers with bilinear world-coordinate interpolation.
    clouds = []
    for name in ('front', 'wrist'):
        cloud = getattr(obs, name + '_point_cloud').astype(np.float32)
        cloud = np.stack([np.asarray(Image.fromarray(cloud[..., c]).resize(
            (128, 128), Image.Resampling.BILINEAR)) for c in range(3)], -1)
        clouds.append(cloud)
    return rgb, state, action, np.stack(clouds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--count', type=int, default=100)
    p.add_argument('--seed-budget', type=int, default=500)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    replay_path = a.output / 'REPLAY_GATE.json'
    if replay_path.exists() and not json.loads(replay_path.read_text())['success']:
        raise RuntimeError('Existing replay gate failed; diagnose and retain recovery evidence before collecting more data')
    env, task = make_env(a.task, 0); enable_depth(task)
    original_init = task._task.init_episode
    def capture_descriptions(index):
        descriptions = original_init(index)
        task._rose_descriptions = descriptions
        return descriptions
    task._task.init_episode = capture_descriptions
    try:
        for seed in range(a.seed_budget):
            if len(list(a.output.glob('*.h5'))) >= a.count:
                break
            dest = a.output / f'{seed:06d}.h5'
            if dest.exists():
                continue
            np.random.seed(seed); started = time.time()
            try:
                demo = task.get_demos(1, live_demos=True, max_attempts=1)[0]
                if not task._task.success()[0]:
                    raise RuntimeError('Demonstration did not reach the success condition')
            except Exception as error:
                # A corrupted simulator must not consume the remaining seed budget.
                collection_failure = str(error).startswith(('Could not collect demos.', 'Demonstration did not reach'))
                with (a.output/'collection.jsonl').open('a') as f:
                    f.write(json.dumps(dict(seed=seed,status='collection_failed' if collection_failure else 'infrastructure_error',error=repr(error)))+'\n')
                if not collection_failure:
                    raise
                continue
            frames = [observations(o) for o in demo]
            # Store original camera/depth/calibration too, so feature extraction is auditable.
            tmp = dest.with_suffix('.tmp')
            with h5py.File(tmp, 'w') as f:
                for name, index in [('rgb',0),('state',1),('pose',2),('pcd',3)]:
                    f.create_dataset(name, data=np.stack([x[index] for x in frames]), compression='lzf')
                f.create_dataset('pose_quat',data=np.stack([np.r_[o.gripper_pose,o.gripper_open] for o in demo]).astype('float32'))
                for camera in ('front','wrist'):
                    f.create_dataset(camera+'_depth',data=np.stack([getattr(o,camera+'_depth') for o in demo]).astype('float32'),compression='lzf')
                    for key in ('intrinsics','extrinsics'):
                        f.create_dataset(camera+'_'+key,data=np.stack([o.misc[camera+'_camera_'+key] for o in demo]))
                f.attrs.update(seed=seed,task=a.task,frames=len(demo),success=True,renderer='nvidia',
                               instruction=task._rose_descriptions[0])
            tmp.replace(dest)
            # Replay the same demonstration's initial state, using RLBench's saved demo RNG.
            if not replay_path.exists():
                _, obs = task.reset_to_demo(demo)
                pose = np.stack([x[2] for x in frames]); stride = 1 if a.task=='open_drawer' else 4
                events = np.flatnonzero(np.diff(pose[:,6])!=0)+1
                ids = np.unique(np.r_[np.arange(stride,len(pose),stride),events,np.maximum(0,events-1),len(pose)-1])
                errors=[]; success=False
                for index in ids:
                    try: task.step(simulator_action(pose[index]))
                    except Exception as error:
                        from rlbench.backend.exceptions import InvalidActionError
                        from pyrep.errors import IKError
                        if not isinstance(error,(InvalidActionError,IKError)): raise
                        errors.append(dict(index=int(index),error=repr(error)))
                    if task._task.success()[0]: success=True; break
                gate=dict(task=a.task,seed=seed,success=success,stride=stride,errors=errors,
                          demo_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
                with (a.output/'replay_attempts.jsonl').open('a') as f:
                    f.write(json.dumps(gate)+'\n')
                replay_path.write_text(json.dumps(gate,indent=2))
                if not success: raise RuntimeError('Shared RGB-D replay gate failed; do not train')
            row=dict(seed=seed,status='success',frames=len(demo),seconds=time.time()-started)
            with (a.output/'collection.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        n=len(list(a.output.glob('*.h5')))
        if n<a.count: raise RuntimeError(f'Only {n}/{a.count} demonstrations collected')
        if not json.loads(replay_path.read_text())['success']: raise RuntimeError('Replay gate not passed')
        (a.output/'DATA_DONE.json').write_text(json.dumps(dict(successful_demos=n,shared_rgbd=True)))
    finally: env.shutdown()


if __name__=='__main__': main()
