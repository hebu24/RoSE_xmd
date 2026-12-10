import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from geometry import reference_from_plan
from attempt_log import attempt_log,malformed_planner_output


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);a=p.parse_args()
    from hamster3d.inference import Hamster3DPredictor
    model=Hamster3DPredictor(str(a.checkpoint));a.output.mkdir(parents=True,exist_ok=True)
    for path in sorted(a.inputs.glob('*.npz')):
        dest=a.output/(path.stem+'.json')
        if dest.exists():continue
        with attempt_log(a.output,int(path.stem),'planner'):
            obs=np.load(path);tic=time.time()
            record=dict(seed=int(obs['seed']),input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),checkpoint=str(a.checkpoint))
            phase='prediction'
            try:
                result=model.predict(Image.fromarray(obs['rgb']),obs['depth'],str(obs['instruction']))
                record.update({k:result[k] for k in ('waypoints','actions','raw_output')})
                phase='adapter'
                values,mask=reference_from_plan(record,obs['intrinsic'],obs['extrinsic'],obs['rgb'].shape)
                record.update(values=values.tolist(),mask=mask.tolist(),status='ok')
            except Exception as e:
                malformed,raw_output=malformed_planner_output(e)
                if not malformed and not (phase=='adapter' and isinstance(e,ValueError)):raise
                if raw_output is not None:record['raw_output']=raw_output
                record.update(status='invalid_plan',error=repr(e))
            record['seconds']=time.time()-tic
            temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2));temp.replace(dest)
            print(json.dumps(dict(seed=record['seed'],status=record['status'],seconds=record['seconds'])),flush=True)


if __name__=='__main__':main()
