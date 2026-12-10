from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from geometry import normalize, map_window, policy_action, policy_state


class DemoDataset(Dataset):
    def __init__(self, folder, batch=64, random_steps=25000, stride=4):
        self.paths = sorted(Path(folder).glob('*.h5'))
        if not self.paths: raise ValueError(f'No demonstrations: {folder}')
        self.batch, self.random_steps = batch, random_steps
        self.episodes = []; self.handles = {}; self.renderers=set()
        for path in self.paths:
            with h5py.File(path,'r') as f:
                pose, state = f['pose'][:], f['state'][:]
                self.renderers.add(str(f.attrs.get('renderer','unrecorded')))
            pose=policy_action(pose);state=policy_state(state)
            # A branch-cut jump is a representation fault, not training noise.
            jump=np.linalg.norm(np.diff(pose[:,3:6],axis=0),axis=1).max()
            if jump>1.0:raise ValueError(f'Rotation discontinuity {jump:.3f} in {path}; revise encoding before training')
            changes = np.flatnonzero(np.diff(pose[:,6]) != 0) + 1
            ids = np.unique(np.r_[np.arange(0,len(pose),stride),changes,np.maximum(0,changes-1),len(pose)-1])
            self.episodes.append((pose[ids],state[ids],ids))
        poses = np.concatenate([x[0] for x in self.episodes]); states = np.concatenate([x[1] for x in self.episodes])
        self.low, self.high = poses.min(0),poses.max(0)
        span = np.maximum(self.high-self.low,.02); self.low -= .05*span; self.high += .05*span
        self.low[6],self.high[6] = 0,1
        self.state_low, self.state_high = states.min(0),states.max(0)
        self.state_high = np.maximum(self.state_high,self.state_low+.02)

    def __len__(self): return 2**31

    def __getitem__(self,index):
        rng = np.random.default_rng(index+1977)
        epi = int(rng.integers(len(self.paths))); pose,state,ids = self.episodes[epi]
        t = int(rng.integers(len(pose)-1)); obs_ids = np.array([max(0,t-1),t])
        if epi not in self.handles: self.handles[epi] = h5py.File(self.paths[epi],'r')
        rgb = np.stack([self.handles[epi]['rgb'][ids[i]] for i in obs_ids]).transpose(0,3,1,2)
        events = np.flatnonzero(np.diff(pose[:,6]) != 0)+1
        ref_ids = np.unique(np.r_[np.linspace(0,len(pose)-1,int(rng.integers(2,13)),dtype=int),events])
        values = pose[ref_ids].copy(); mask = np.zeros_like(values)
        if index//self.batch < self.random_steps:
            mask = (rng.random(values.shape) < rng.uniform(.1,.9)).astype(np.float32)
        else:
            mask[:,:3] = 1
            mask[np.isin(ref_ids,events),6] = 1
            # Train small reference errors without changing action labels.
            values[:,:3] += rng.normal(0,.005,values[:,:3].shape)
        if rng.random()<.1: mask[:] = 0
        windows = []
        for obs_t in obs_ids:
            cursor = max(0,int(np.searchsorted(ref_ids,obs_t,side='right'))-1)
            windows.append(map_window(values,mask,cursor,self.low,self.high))
        target_ids = np.minimum(np.arange(t+1,t+17),len(pose)-1)
        actions = normalize(pose[target_ids],self.low,self.high).astype(np.float32)
        return dict(rgb=rgb.copy(),state=state[obs_ids].copy(),window=np.stack(windows),actions=actions)
