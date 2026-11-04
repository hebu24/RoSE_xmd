"""Read-only evidence snapshot; run from either RoSE project root."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

root = Path.cwd()
families = [
    'outputs/dit_stc_20261102',
    'outputs/mam_lift_poke_20261101',
    'outputs/maniskill_paper_suite_20261102',
    'outputs/baselines/md20261028/fresh640_seed290000_20261029',
]
result = {'checked_at': datetime.datetime.now().astimezone().isoformat(),
          'root': str(root), 'disk': shutil.disk_usage(root)._asdict(),
          'states': [], 'runs': []}
for family in families:
    for task in sorted((root / family).glob('*-v1')):
        status = task / 'status.json'
        if status.exists():
            state = json.loads(status.read_text())
            state['status_path'] = str(status.relative_to(root))
            state['process_alive'] = {k: Path('/proc', str(state[k])).exists()
                                      for k in ['pid', 'supervisor_pid'] if state.get(k)}
            logfile = task / (state.get('stage', '') + '.log')
            if logfile.is_file():
                with logfile.open('rb') as f:
                    f.seek(max(0, logfile.stat().st_size - 65536))
                    tail = f.read().decode(errors='replace')
                matches = re.findall(r'(\d+)/(\d+) \[', tail)
                state['progress'] = list(map(int, matches[-1])) if matches else None
                state['log_tail'] = tail[-1500:]
                state['log_mtime'] = logfile.stat().st_mtime
            result['states'].append(state)
        for metric in sorted(task.glob('runs/*/eval_metrics.jsonl')):
            if 'smoke' in str(metric):
                continue
            rows = []
            incomplete_lines = 0
            raw = metric.read_bytes()
            for line in raw.decode().splitlines():
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    incomplete_lines += 1
            ranked = sorted([r for r in rows if 'success_once' in r],
                            key=lambda r: r['success_once'], reverse=True)[:3]
            run = metric.parent
            entry = {
                'task': task.name, 'family': family, 'run': run.name,
                'metrics_path': str(metric.relative_to(root)),
                'metrics_sha256': hashlib.sha256(raw).hexdigest(),
                'metrics': rows, 'incomplete_lines': incomplete_lines,
                'top3': [{k: r[k] for k in ['iteration', 'success_once']} for r in ranked],
                'top3_mean': sum(r['success_once'] for r in ranked) / 3 if len(ranked) == 3 else None,
                'done': (task / (run.name + '.done')).exists(),
                'checkpoints': sorted(p.name for p in (run / 'checkpoints').glob('*.pt')),
            }
            for filename in ['resolved_args.json', 'top3.json']:
                p = run / filename
                if p.exists():
                    entry[filename] = json.loads(p.read_text())
            p = task / (run.name + '_protocol.json')
            if p.exists():
                entry['protocol'] = json.loads(p.read_text())
            result['runs'].append(entry)
result['gpus'] = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used',
     '--format=csv,noheader'], text=True).splitlines()
print(json.dumps(result, indent=2))
