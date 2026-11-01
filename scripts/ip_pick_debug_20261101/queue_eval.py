"""Re-evaluate the four retained IP checkpoints with corrected STPM state layout."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'outputs/ip_pick_debug_20261101'
STATUS = OUT / 'fixed100_queue.status.json'

def now():
    return datetime.datetime.now().astimezone().isoformat()

def write_status(state):
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATUS)

if STATUS.exists():
    raise RuntimeError(f'Refusing overwrite: {STATUS}')
state = {'state': 'RUNNING', 'pid': os.getpid(), 'started': now(), 'completed': [],
         'protocol': '20 held-out source demonstrations x 5 mask slots = 100 episodes; seed 1; horizon 160',
         'scope': 'Retained checkpoints only, not the corrected Top-3 over all 60 historical evaluations',
         'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [HERE/'source/train_mam.py', HERE/'run_eval.py', HERE/'diagnostic_hooks.py']}}
write_status(state)
for checkpoint, tag in [('latest.pt', 'latest_fixed100'), ('top_10000.pt', 'iter10000_fixed100'),
                        ('top_15000.pt', 'iter15000_fixed100'), ('top_20000.pt', 'iter20000_fixed100')]:
    state.update(current=tag, checkpoint=checkpoint, updated=now())
    write_status(state)
    rc = subprocess.call([sys.executable, str(HERE/'run_eval.py'), '--checkpoint', checkpoint,
                          '--mode', 'fixed', '--sources', '20', '--tag', tag], cwd=ROOT)
    if rc:
        state.update(state='FAILED', returncode=rc, ended=now())
        write_status(state)
        raise SystemExit(rc)
    metrics = [json.loads(line) for line in (OUT/'runs'/tag/'eval_metrics.jsonl').read_text().splitlines()]
    assert len(metrics) == 1
    assert sum(v['num_episodes'] for v in metrics[0]['by_mask_slot'].values()) == 100
    state['completed'].append({'tag': tag, 'checkpoint': checkpoint, 'metrics': metrics[0], 'ended': now()})
    write_status(state)
state.update(state='DONE', current=None, ended=now(), returncode=0)
write_status(state)
