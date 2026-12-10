"""Serial full-budget repairs for the remaining Figure4 spatial-mask deficits."""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--task',required=True,choices=['PickCube-v1','LiftPegUpright-v1','PokeCube-v1'])
parser.add_argument('--gpu',required=True)
parser.add_argument('--wait-default',action='store_true')
args=parser.parse_args()
root=Path(__file__).resolve().parents[2]
base=root/'outputs/dense_mask_debug_20261108'
work=base/(args.task+'_targeted_repair_queue')
work.mkdir(parents=True,exist_ok=False)
state={'state':'WAITING','pid':os.getpid(),'task':args.task,'gpu':args.gpu,'completed':[]}
def record():
    state['updated']=datetime.datetime.now().astimezone().isoformat()
    tmp=work/'status.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(work/'status.json')
try:
    if args.wait_default:
        state['stage']='wait_dense0p5';deadline=time.monotonic()+24*3600
        while True:
            status=json.loads((base/(args.task+'_rescaled_policy')/'status.json').read_text())
            if status['state']=='DONE':break
            if status['state']=='FAILED':raise RuntimeError('Prior dense0.5 run failed; inspect before advancing')
            if time.monotonic()>deadline:raise TimeoutError('Prior run wait exceeded24h')
            record();time.sleep(30)
    for name in ['fig4_3D_points_0p2','fig4_3D_points_7of15']:
        command=[sys.executable,str(root/'scripts/dense_mask_debug_20261108/run_rescaled_policy.py'),
                 '--task',args.task,'--gpu',args.gpu,'--run',name]
        with (work/(name+'.log')).open('x') as log:
            proc=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
            state.update(state='RUNNING',stage=name,child_pid=proc.pid,argv=command);record();rc=proc.wait()
        assert rc==0,f'{name} exit{rc}'
        result=json.loads((base/(args.task+'_rescaled_policy_'+name)/'status.json').read_text())
        assert result['state']=='DONE' and result['eval_points']==20
        state['completed'].append({'run':name,'returncode':rc,'top3_sr':result['top3_sr'],'acceptance':'pending review'})
        record()
    state.update(state='DONE',child_pid=None);record()
except BaseException as exc:
    state.update(state='FAILED',error=repr(exc));record();raise
