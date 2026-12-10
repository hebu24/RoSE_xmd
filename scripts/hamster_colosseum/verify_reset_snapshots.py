"""Verify cached initial observations after a fresh simulator initialization."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from cached_reset import reset_to_cached_scene


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    records=[]
    for path in sorted(a.inputs.glob('*.npz')):
        initial=np.load(path);state_path=a.inputs/str(initial['reset_state_file'])
        assert hashlib.sha256(state_path.read_bytes()).hexdigest()==str(initial['reset_state_sha256'])
        state=json.loads(state_path.read_text());seed=int(initial['seed'])
        env,task,obs=reset_to_cached_scene(a.task,seed,'none',initial,a.output/'attempts.jsonl',state=state)
        try:
            row=dict(seed=seed,rgb_exact=bool(np.array_equal(obs.front_rgb,initial['rgb'])),
                     depth_max=float(np.abs(obs.front_depth-initial['depth']).max()),state_error=task._snapshot_restore_error)
            records.append(row);print(json.dumps(row),flush=True)
        finally:env.shutdown()
    (a.output/'summary.json').write_text(json.dumps(dict(verified=len(records),records=records),indent=2))


if __name__=='__main__':main()
