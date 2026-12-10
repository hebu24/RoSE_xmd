"""Successful expert demos for training; independent initial states for planner tests."""
import argparse
import hashlib
import json
import logging
import os
import time
from pathlib import Path
import h5py
import numpy as np
from environment import make_env, pack_observation, snapshot, TASKS


def main():
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(); p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--count', type=int, default=100)
    p.add_argument('--start', type=int, default=0); p.add_argument('--initial-only', action='store_true')
    p.add_argument('--reset-snapshot',action='store_true')
    p.add_argument('--success-count', type=int, default=0)
    p.add_argument('--perturbation', default='none'); a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    env, task = make_env(a.task, a.start, a.perturbation)
    try:
        for seed in range(a.start, a.start + a.count):
            if a.success_count and len(list(a.output.glob('*.h5')))>=a.success_count:break
            path = a.output / f'{seed:06d}.{"npz" if a.initial_only else "h5"}'
            if path.exists(): continue
            start = time.time(); np.random.seed(seed)
            if a.initial_only:
                # Recreate per seed so perturbation RNG and reset RNG are identical at evaluation.
                env.shutdown(); env, task = make_env(a.task, seed, a.perturbation)
                descriptions, obs = task.reset()
                if a.reset_snapshot:
                    from scene_snapshot import capture,restore
                    state=capture(task);obs=restore(task,state)
                    state_path=a.output/'reset_states'/f'{seed:06d}.json';state_path.parent.mkdir(exist_ok=True)
                    state_path.write_text(json.dumps(state))
                snapshot(path, obs, descriptions, seed)
                if a.reset_snapshot:
                    with np.load(path) as saved:payload={k:saved[k] for k in saved.files}
                    np.savez_compressed(path,**payload,reset_protocol='named_initial_state_v1',
                                        reset_state_file=f'reset_states/{seed:06d}.json',
                                        reset_state_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest())
                print(json.dumps(dict(seed=seed, status='initial', seconds=time.time()-start)), flush=True)
                continue
            try:
                demo = task.get_demos(1, live_demos=True, max_attempts=1)[0]
                assert task._task.success()[0], 'Expert demo not successful'
                arrays = [pack_observation(o) for o in demo]
                tmp = path.with_suffix('.tmp')
                with h5py.File(tmp, 'w') as f:
                    f.create_dataset('rgb', data=np.stack([x[0] for x in arrays]), compression='lzf')
                    f.create_dataset('state', data=np.stack([x[1] for x in arrays]))
                    f.create_dataset('pose', data=np.stack([x[2] for x in arrays]))
                    f.attrs.update(seed=seed, task=a.task, frames=len(demo), success=True,
                                   renderer=os.environ.get('ROSE_RENDERER','unrecorded'))
                tmp.replace(path)
                result = dict(seed=seed, status='success', frames=len(demo), seconds=time.time()-start)
            except Exception as e:
                result = dict(seed=seed, status='collection_failed', error=repr(e), seconds=time.time()-start)
            with (a.output/'collection.jsonl').open('a') as f: f.write(json.dumps(result)+'\n')
            print(json.dumps(result), flush=True)
    finally:
        env.shutdown()
    if a.success_count:
        n=len(list(a.output.glob('*.h5')))
        if n<a.success_count:raise RuntimeError(f'Only {n}/{a.success_count} demos collected within seed budget')
        if a.success_count>=100:
            (a.output/'DATA_DONE.json').write_text(json.dumps(dict(successful_demos=n)))


if __name__ == '__main__': main()
