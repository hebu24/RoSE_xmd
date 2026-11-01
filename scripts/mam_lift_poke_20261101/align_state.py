"""Permute both normalized values and metadata to Gym Dict's sorted leaf order."""
import json
import h5py
import numpy as np

def align(path):
    with h5py.File(path,'r+') as f:
        meta=f['meta']
        old=json.loads(meta['state_schema_json'][()].decode())
        new=sorted(old,key=lambda x:x['path'])
        index=np.asarray([i for x in new for i in range(x['start'],x['end'])])
        if np.array_equal(index,np.arange(len(index))):
            return
        for k in ('state_min','state_max'):
            values=meta[k][()][index]
            meta[k][...]=values
        offset=0
        for entry in new:
            entry['start']=offset
            offset+=entry['dim']
            entry['end']=offset
        del meta['state_schema_json']
        meta.create_dataset('state_schema_json',data=json.dumps(new).encode())
        del meta['state_paths']
        meta.create_dataset('state_paths',data=np.asarray([x['path'] for x in new],dtype='S'))
        for key in f:
            if key.startswith('traj_'):
                state=f[key]['obs/state']
                state[...]=state[()][:,index]

if __name__=='__main__':
    import sys
    for path in sys.argv[1:]: align(path)
