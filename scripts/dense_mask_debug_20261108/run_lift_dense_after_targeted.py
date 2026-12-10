"""Complete the three-task corrected dense0.5 comparison after Lift's active queue."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
base = root / 'outputs/dense_mask_debug_20261108'
work = base / 'lift_dense_after_targeted_queue'
work.mkdir(parents=True, exist_ok=False)
state = {'state': 'WAITING', 'pid': os.getpid(), 'stage': 'wait_Lift_targeted_DONE'}


def record():
    state['updated'] = datetime.datetime.now().astimezone().isoformat()
    temp = work / 'status.tmp'
    temp.write_text(json.dumps(state, indent=2))
    temp.replace(work / 'status.json')


try:
    deadline = time.monotonic() + 48 * 3600
    while True:
        prior = json.loads((base / 'LiftPegUpright-v1_targeted_repair_queue/status.json').read_text())
        if prior['state'] == 'DONE':
            assert len(prior['completed']) == 2
            break
        if prior['state'] == 'FAILED':
            raise RuntimeError('Lift targeted queue failed; inspect before advancing')
        if time.monotonic() > deadline:
            raise TimeoutError('Lift targeted queue wait exceeded 48 hours')
        record()
        time.sleep(30)
    command = [sys.executable, str(root / 'scripts/dense_mask_debug_20261108/run_rescaled_policy.py'),
               '--task', 'LiftPegUpright-v1', '--gpu', '0']
    with (work / 'launch.log').open('x') as log:
        proc = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        state.update(state='RUNNING', stage='Lift_dense0p5', child_pid=proc.pid, argv=command)
        record()
        rc = proc.wait()
    assert rc == 0, f'Lift dense0.5 exit {rc}'
    result = json.loads((base / 'LiftPegUpright-v1_rescaled_policy/status.json').read_text())
    assert result['state'] == 'DONE' and result['eval_points'] == 20
    state.update(state='DONE', child_pid=None, top3_sr=result['top3_sr'], acceptance='pending review')
    record()
except BaseException as exc:
    state.update(state='FAILED', error=repr(exc))
    record()
    raise
