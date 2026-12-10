"""Run the corrected Lift and Pick expert audits in order on the selected GPU."""
import json
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parents[2]
work=root/'outputs/dense_mask_debug_20261108/remaining_offline_queue'
work.mkdir(parents=True,exist_ok=False)
state={'state':'RUNNING','completed':[]}
try:
    for task in ['LiftPegUpright-v1','PickCube-v1']:
        state['stage']=task
        with (work/(task+'.log')).open('x') as log:
            proc=subprocess.Popen([sys.executable,str(root/'scripts/dense_mask_debug_20261108/offline_rescaled.py'),'--task',task],cwd=root,stdout=log,stderr=subprocess.STDOUT)
            state['child_pid']=proc.pid;(work/'status.json').write_text(json.dumps(state,indent=2));rc=proc.wait()
        assert rc==0,f'{task} offline exit{rc}'
        state['completed'].append(task)
    state['state']='DONE';(work/'status.json').write_text(json.dumps(state,indent=2))
except BaseException as exc:
    state.update(state='FAILED',error=repr(exc));(work/'status.json').write_text(json.dumps(state,indent=2));raise
