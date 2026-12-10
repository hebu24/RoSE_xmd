import bootstrap
from pathlib import Path
import h5py
import numpy as np
from torch.utils.data import Dataset


def path_tokens(values, slots=32):
    values=np.asarray(values,np.float32)
    if not 1<=len(values)<=slots:raise ValueError(f'Path has {len(values)} points; capacity {slots}')
    progress=np.linspace(0,1,len(values),dtype=np.float32)
    colors=np.stack((1-progress,np.zeros_like(progress),progress),-1)
    pad=slots-len(values)
    return np.pad(values[:,:3],((0,pad),(0,0)),mode='edge'),np.pad(colors,((0,pad),(0,0)),mode='edge')


class RGBDDataset(Dataset):
    def __init__(self,data,features,stride=4):
        self.paths=sorted(Path(data).glob('*.h5'));self.features=Path(features)
        self.episodes=[];self.handles={};self.feature_handles={};self.languages={}
        if not self.paths:raise ValueError('No shared RGB-D demonstrations')
        for path in self.paths:
            with h5py.File(path) as f:
                if f.attrs['renderer']!='nvidia':raise ValueError('Renderer mismatch')
                pose=f['pose_quat'][:]
            events=np.flatnonzero(np.diff(pose[:,-1])!=0)+1
            ids=np.unique(np.r_[np.arange(0,len(pose),stride),events,np.maximum(0,events-1),len(pose)-1])
            self.episodes.append((pose[ids],ids))
            with h5py.File(self.features/path.name) as f:
                if f.attrs.get('cache_version','')!='fp32_no_tf32_then_fp16_v2':raise ValueError('Feature precision mismatch')
                self.languages[path.name]=f['language'][:]
        xyz=np.concatenate([x[0][:,:3] for x in self.episodes])
        self.bounds=np.stack((xyz.min(0)-.04,xyz.max(0)+.04)).astype(np.float32)

    def __len__(self):return 2**31

    def __getitem__(self,index):
        rng=np.random.default_rng(index+1977);epi=int(rng.integers(len(self.paths)))
        pose,ids=self.episodes[epi];t=int(rng.integers(len(pose)-1));name=self.paths[epi].name
        if epi not in self.handles:
            self.handles[epi]=h5py.File(self.paths[epi],'r');self.feature_handles[epi]=h5py.File(self.features/name,'r')
        f=self.handles[epi];features=self.feature_handles[epi]
        events=np.flatnonzero(np.diff(pose[:,-1])!=0)+1
        refs=np.unique(np.r_[np.linspace(0,len(pose)-1,int(rng.integers(2,13)),dtype=int),events])
        xyz,colors=path_tokens(pose[refs])
        history=np.maximum(0,np.arange(t-2,t+1))
        target=np.minimum(np.arange(t+1,t+21),len(pose)-1)
        return dict(features={k:features[k][ids[t]].astype(np.float32) for k in ('res3','res4','res5')},
                    pcd=f['pcd'][ids[t]].transpose(0,3,1,2),language=self.languages[name],
                    proprio=pose[history,None,:7],action=pose[target,None],xyz=xyz,colors=colors)


def collate(rows):
    import torch
    from torch.utils.data import default_collate
    language=[row.pop('language') for row in rows]
    # Repeat the actual EOS feature for padding; evaluation follows the same rule.
    length=max(len(x) for x in language)
    result=default_collate(rows)
    result['language']=torch.from_numpy(np.stack([np.pad(x,((0,length-len(x)),(0,0)),mode='edge') for x in language]))
    return result

