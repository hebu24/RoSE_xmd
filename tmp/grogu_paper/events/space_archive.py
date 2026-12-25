"""Offload closed, fully evaluated non-best RoSE weights when NFS space is low."""
import subprocess
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[3]
root = '/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20/'
dest = repo/'outputs/grogu-repair-dec20-archive'
dest.mkdir(parents=True, exist_ok=True)
ssh = ['ssh', '-S', '/tmp/rose-dec10-%C', 'grogu']
query = """
import json, shutil
from pathlib import Path
base = Path.cwd()
if shutil.disk_usage(base).free >= 26*1024**3:
    raise SystemExit
for m in ('dp','dit','stc','ip_random','ip_refmix'):
    ck = base/m/'checkpoints'
    last, best = ck/'last', ck/'best'
    journal = base/m/'logs/eval_metrics.jsonl'
    if not (last.exists() and best.exists() and journal.exists()):
        continue
    for line in journal.read_text().splitlines():
        step = int(json.loads(line)['step'])
        p = ck/f'{step:06d}'
        model = p/'pretrained_model/model.safetensors'
        if step < int(last.resolve().name) and p != best.resolve() and not (p/'training_state').exists() and model.is_file():
            print(model.relative_to(base))
"""
subprocess.run([sys.executable, str(repo/'tmp/grogu_paper/connection.py')], check=True)
files = subprocess.check_output(ssh+[f'cd {root} && python3 -'], input=query.encode())
if files:
    subprocess.run(['rsync','-a','--checksum','--remove-source-files','--files-from=-','-e','ssh -S /tmp/rose-dec10-%C',
                    'grogu:'+root, str(dest)+'/'], input=files, check=True)
