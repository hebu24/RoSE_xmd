"""Retry simulator initialization only to recover a predetermined cached scene.

No policy action or success signal is used to decide whether to retry.
"""
import json
import time
import numpy as np
from environment import make_env


def reset_to_cached_scene(task_name,seed,perturbation,initial,log,max_attempts=5,state=None):
    for attempt in range(1,max_attempts+1):
        env,task=make_env(task_name,seed,perturbation)
        try:
            _,obs=task.reset()
            if state is not None:
                from scene_snapshot import restore
                obs=restore(task,state)
            rgb_error=np.abs(obs.front_rgb.astype(float)-initial['rgb'].astype(float))
            depth_error=np.abs(obs.front_depth-initial['depth'])
            match=(np.array_equal(obs.front_rgb,initial['rgb']) and
                   np.allclose(obs.front_depth,initial['depth'],atol=1e-5) and
                   np.allclose(obs.misc['front_camera_intrinsics'],initial['intrinsic'],atol=1e-7) and
                   np.allclose(obs.misc['front_camera_extrinsics'],initial['extrinsic'],atol=1e-7))
            row=dict(seed=seed,attempt=attempt,time=time.time(),status='matched' if match else 'scene_mismatch',
                     reset_protocol='named_initial_state_v1' if state is not None else 'seed_only',
                     placement_retries=int(task._scene._attempts),rgb_mae=float(rgb_error.mean()),
                     rgb_max=float(rgb_error.max()),depth_mae=float(depth_error.mean()),depth_max=float(depth_error.max()),
                     state_error=getattr(task,'_snapshot_restore_error',None) if state is not None else None)
            with log.open('a') as stream:stream.write(json.dumps(row)+'\n')
            if match:return env,task,obs
        except BaseException:
            env.shutdown()
            raise
        env.shutdown()
    raise RuntimeError(f'Cached scene still differs after {max_attempts} initialization attempts for seed {seed}; episode remains pending')
