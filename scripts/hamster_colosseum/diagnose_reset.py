"""Read-only cached/reset RGB-D comparison; never changes cached scenes or plans."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from environment import make_env,snapshot


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--cached',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repeat',type=int,default=3);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    old=np.load(a.cached);records=[]
    for i in range(a.repeat):
        env,task=make_env(a.task,a.seed)
        try:
            rng_before=hashlib.sha256(repr(np.random.get_state()).encode()).hexdigest()
            descriptions,obs=task.reset();snapshot(a.output/f'reset_{i}.npz',obs,descriptions,a.seed)
            rgb=np.abs(obs.front_rgb.astype(float)-old['rgb'].astype(float));depth=np.abs(obs.front_depth-old['depth'])
            row=dict(repeat=i,rng_before=rng_before,rgb_equal=bool(np.array_equal(obs.front_rgb,old['rgb'])),rgb_mae=float(rgb.mean()),
                     rgb_max=float(rgb.max()),rgb_changed_pixels=int(np.any(rgb!=0,axis=-1).sum()),
                     depth_matches=bool(np.allclose(obs.front_depth,old['depth'],atol=1e-5)),
                     depth_mae=float(depth.mean()),depth_max=float(depth.max()),
                     intrinsic_max=float(np.abs(obs.misc['front_camera_intrinsics']-old['intrinsic']).max()),
                     extrinsic_max=float(np.abs(obs.misc['front_camera_extrinsics']-old['extrinsic']).max()),
                     gripper_pose=obs.gripper_pose.tolist())
            records.append(row);print(json.dumps(row),flush=True)
        finally:env.shutdown()
    (a.output/'summary.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':main()
