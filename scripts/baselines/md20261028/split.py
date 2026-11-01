"""Validate replayed episodes and create disjoint 500/100 raw-action splits."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('source', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--train',type=int,default=500)
p.add_argument('--eval',type=int,default=100)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
meta=json.loads(a.source.with_suffix('.json').read_text())
episodes={int(x['episode_id']):x for x in meta['episodes']}
valid=[]; seeds={}
with h5py.File(a.source) as f:
    for key in sorted(f):
        if not key.startswith('traj_'): continue
        i=int(key[5:]); g=f[key]; ep=episodes[i]
        actions=g['actions'][:]
        assert actions.ndim==2 and actions.shape[1]==7 and np.isfinite(actions).all(), key
        assert len(g['obs/agent/qpos'])==len(actions)+1, key
        assert g['obs/sensor_data/base_camera/rgb'].shape[1:]==(128,128,3), key
        # Success filter only; do not trim trajectories or tune on evaluation results.
        if 'success' not in g or not np.asarray(g['success']).any(): continue
        seed=ep.get('reset_kwargs',{}).get('seed',ep.get('episode_seed'))
        if isinstance(seed,list): seed=seed[0]
        assert seed is not None and int(seed) not in seeds.values(), ('duplicate/missing seed',seed)
        seeds[i]=int(seed); valid.append(i)
    assert len(valid)>=a.train+a.eval, (len(valid),a.train+a.eval)
    perm=np.random.default_rng(0).permutation(sorted(valid)).tolist()
    selected={'train':sorted(perm[:a.train]),'eval':sorted(perm[a.train:a.train+a.eval])}
    for name,ids in selected.items():
        with h5py.File(a.output/f'{name}.h5','x') as dst:
            for k,v in f.attrs.items(): dst.attrs[k]=v
            for k in f:
                if not k.startswith('traj_'): f.copy(k,dst)
            for j,i in enumerate(ids):
                f.copy(f'traj_{i}',dst,name=f'traj_{j}')
                if 'source_episode_id' not in dst[f'traj_{j}']:
                    dst[f'traj_{j}'].create_dataset('source_episode_id',data=i)
        out={k:v for k,v in meta.items() if k!='episodes'}
        out['episodes']=[dict(episodes[i],episode_id=j,source_episode_id=i) for j,i in enumerate(ids)]
        out['split_info']={'split':name,'source':str(a.source),'seed':0,'normalization':'none','mask':'none'}
        (a.output/f'{name}.json').write_text(json.dumps(out,indent=2))
assert not set(seeds[i] for i in selected['train']) & set(seeds[i] for i in selected['eval'])
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
manifest={'source':str(a.source),'source_sha256':digest(a.source),'valid_count':len(valid),'split_seed':0,
          'ids':selected,'seeds':{k:[seeds[i] for i in v] for k,v in selected.items()},
          'files':{p.name:digest(p) for p in a.output.iterdir()},'preprocessing':'no trimming; raw pd_ee_pose; train-only normalization at training'}
(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('VALIDATED',len(selected['train']),len(selected['eval']),flush=True)
