import json
from pathlib import Path
import numpy as np,h5py
r=Path(__file__).resolve().parents[1];src=r/'debug/data/PokeCube-v1/train.h5';dst=r/'baseline_round2/data/PokeCube-v1/train.h5';dst.parent.mkdir(parents=True,exist_ok=True)
meta=json.loads(src.with_suffix('.json').read_text());records=[]
with h5py.File(src) as f,h5py.File(dst,'w') as out:
 for key in f:
  if not key.startswith('traj_'):f.copy(key,out);continue
  g=f[key];n=len(g['actions']);success=np.asarray(g['success']).reshape(-1).astype(int)
  stable=np.flatnonzero(np.convolve(success,np.ones(6,dtype=int),'valid')==6)
  end=int(stable[0])+6 if len(stable) else n
  assert 0<end<=n
  dstg=out.create_group(key)
  def copy_group(source,target):
   for k,v in source.attrs.items():target.attrs[k]=v
   for name,obj in source.items():
    if isinstance(obj,h5py.Group):copy_group(obj,target.create_group(name));continue
    value=obj[:end+(obj.shape[0]==n+1)] if obj.ndim and obj.shape[0] in (n,n+1) else obj[()]
    kw={'compression':'gzip','compression_opts':1} if np.asarray(value).ndim and np.asarray(value).size>256 else {}
    d=target.create_dataset(name,data=value,**kw)
    for k,v in obj.attrs.items():d.attrs[k]=v
  copy_group(g,dstg)
  assert np.array_equal(dstg['actions'][:],g['actions'][:end])
  assert len(dstg['obs/agent/qpos'])==end+1
  i=int(key[5:]);meta['episodes'][i]['elapsed_steps']=end
  records.append({'trajectory':key,'source_id':int(g['source_episode_id'][()]),'original_steps':n,'trimmed_steps':end,'terminal_success':bool(success[end-1])})
dst.with_suffix('.json').write_text(json.dumps(meta,indent=2));(dst.parent/'trim_manifest.json').write_text(json.dumps({'rule':'end after first 6 consecutive success frames; no evaluation data modified','source':str(src),'records':records},indent=2))
print('frames',sum(x['original_steps'] for x in records),'->',sum(x['trimmed_steps'] for x in records),'terminal_success',sum(x['terminal_success'] for x in records),flush=True)
