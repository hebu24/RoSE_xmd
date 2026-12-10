"""Same IP samples, with temporal axis-angle unwrapping when the chart crosses pi.

The original dataset stays unchanged for existing checkpoint/source compatibility.
Only the loading/normalization path differs; sample/mask generation is inherited.
"""
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from data import DemoDataset
from geometry import policy_action,policy_state
from rotation_continuity import unwrap_sequence


class ContinuousDemoDataset(DemoDataset):
    def __init__(self,folder,batch=64,random_steps=25000,stride=4):
        self.paths=sorted(Path(folder).glob('*.h5'))
        if not self.paths:raise ValueError(f'No demonstrations: {folder}')
        self.batch,self.random_steps=batch,random_steps
        self.episodes=[];self.handles={};self.renderers=set();self.continuous_rotation=True;self.rotation_audit=[]
        for path in self.paths:
            with h5py.File(path,'r') as f:
                pose,state=policy_action(f['pose'][:]),policy_state(f['state'][:])
                self.renderers.add(str(f.attrs.get('renderer','unrecorded')))
            original=pose[:,3:6].copy();stable=unwrap_sequence(original)
            error=(Rotation.from_rotvec(original).inv()*Rotation.from_rotvec(stable)).magnitude().max()
            jump=np.linalg.norm(np.diff(stable,axis=0),axis=1).max()
            if error>1e-5 or jump>1.0:raise ValueError(f'Unwrapping failed physical equivalence/continuity: {path}, {error}, {jump}')
            pose[:,3:6]=stable;state[:,3:6]=stable
            self.rotation_audit.append(dict(file=path.name,max_rotation_error=float(error),max_step=float(jump),changed=bool(np.max(np.abs(original-stable))>1e-4)))
            changes=np.flatnonzero(np.diff(pose[:,6])!=0)+1
            ids=np.unique(np.r_[np.arange(0,len(pose),stride),changes,np.maximum(0,changes-1),len(pose)-1])
            self.episodes.append((pose[ids],state[ids],ids))
        poses=np.concatenate([x[0] for x in self.episodes]);states=np.concatenate([x[1] for x in self.episodes])
        self.low,self.high=poses.min(0),poses.max(0)
        span=np.maximum(self.high-self.low,.02);self.low-=.05*span;self.high+=.05*span
        self.low[6],self.high[6]=0,1
        self.state_low,self.state_high=states.min(0),states.max(0)
        self.state_high=np.maximum(self.state_high,self.state_low+.02)
