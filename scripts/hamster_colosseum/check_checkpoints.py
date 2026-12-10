"""Read-only checkpoint audit, safe while atomic latest.pt replacement continues."""
import argparse
import json
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);records=[]
    for path in sorted(a.root.glob('*/policy/*.pt')):
        ck=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        cfg=ck['config'];assert cfg['demos']==100 and cfg['renderers']==['nvidia']
        assert 0<ck['step']<=cfg['steps']
        counts={}
        for key in ('model','ema'):
            if key not in ck:continue
            counts[key]=sum(x.numel() for x in ck[key].values())
            assert all(not x.is_floating_point() or bool(torch.isfinite(x).all()) for x in ck[key].values()),(path,key)
        if path.name=='latest.pt':
            assert all(k in ck for k in ('optimizer','rng','cuda_rng'))
            assert ck['optimizer']['state']
        records.append(dict(path=str(path),step=int(ck['step']),demos=cfg['demos'],action=cfg['action'],
                            finite=True,tensor_elements=counts,resumable='optimizer' in ck))
        del ck
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(records,indent=2));print(json.dumps(records,indent=2))


if __name__=='__main__':main()
