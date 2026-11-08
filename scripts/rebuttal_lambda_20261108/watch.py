"""Print new completed conditions while the durable queues run."""
import json
from pathlib import Path
import time

root=Path(__file__).resolve().parents[2]/'outputs/rebuttal_lambda_20261108'
seen=set()
while True:
    files=[f for task in ['PickCube-v1','PokeCube-v1','LiftPegUpright-v1']
           for f in (root/task).glob('*_lambda_*.json') if not f.stem.endswith('_noise')]
    for f in sorted(files):
        if f in seen:continue
        data=json.loads(f.read_text());seen.add(f)
        print(json.dumps({k:data[k] for k in ['task','condition','strength','success_count','ce_l2','elapsed_seconds']}),flush=True)
    if len(files)==30:
        print('ALL_1500_ROLLOUTS_COMPLETE',flush=True);break
    for gpu in [0,1]:
        try:state=json.loads((root/f'queue_gpu{gpu}.json').read_text())
        except (FileNotFoundError,json.JSONDecodeError):continue
        if state.get('state')=='FAILED':
            raise RuntimeError(state)
    time.sleep(10)
