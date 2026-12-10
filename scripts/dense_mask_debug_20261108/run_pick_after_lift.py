"""Serialize the remaining corrected STPM jobs on GPU1, alongside one policy."""
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
work = root/'outputs/dense_mask_debug_20261108/pick_stpm_queue'
work.mkdir(parents=True, exist_ok=False)
state = {'state':'WAITING', 'stage':'LiftPegUpright-v1_rescaled_stpm', 'pid':os.getpid()}
def record():
    state['updated'] = datetime.datetime.now().astimezone().isoformat()
    tmp=work/'status.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(work/'status.json')
try:
    deadline=time.monotonic()+12*3600
    while True:
        s=json.loads((work.parent/'LiftPegUpright-v1_rescaled_stpm/status.json').read_text())
        if s['state']=='DONE':break
        if s['state']=='FAILED':raise RuntimeError('Lift corrected STPM failed; inspect before continuing')
        if time.monotonic()>deadline:raise TimeoutError('Lift dependency exceeded 12h')
        record();time.sleep(30)
    command=[sys.executable,str(root/'scripts/dense_mask_debug_20261108/run_rescaled_stpm.py'),'--task','PickCube-v1']
    with (work/'launch.log').open('x') as log:
        proc=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
        state.update(state='RUNNING',stage='PickCube-v1_rescaled_stpm',child_pid=proc.pid,argv=command);record()
        rc=proc.wait()
    state['returncode']=rc
    assert rc==0
    state['state']='DONE';record()
except BaseException as exc:
    state.update(state='FAILED',error=repr(exc));record();raise
