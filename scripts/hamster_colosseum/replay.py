import argparse
import json
import os
from pathlib import Path
import h5py
import numpy as np
from environment import make_env,TASKS
from geometry import simulator_action


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=TASKS,required=True);p.add_argument('--demo',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=4);a=p.parse_args()
    with h5py.File(a.demo,'r') as f:pose=f['pose'][:];seed=int(f.attrs['seed'])
    env,task=make_env(a.task,seed)
    try:
        np.random.seed(seed);_,obs=task.reset()
        error=float(np.max(np.abs(obs.gripper_pose[:3]-pose[0,:3])))
        if error>.001:raise ValueError(f'Replay reset mismatch: {error}')
        events=np.flatnonzero(np.diff(pose[:,6])!=0)+1
        ids=np.unique(np.r_[np.arange(a.stride,len(pose),a.stride),events,np.maximum(0,events-1),len(pose)-1])
        failures=[];success=False
        for i in ids:
            try:obs,reward,terminated=task.step(simulator_action(pose[i]))
            except Exception as e:failures.append(dict(index=int(i),error=repr(e)));continue
            if task._task.success()[0]:success=True;break
        result=dict(task=a.task,seed=seed,success=success,stride=a.stride,controller=os.environ.get('ROSE_COLOSSEUM_ARM','planning'),reset_error=error,errors=failures)
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        if not success:raise RuntimeError('Expert action replay failed; do not launch training')
    finally:env.shutdown()


if __name__=='__main__':main()
