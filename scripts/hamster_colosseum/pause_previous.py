"""Audit and stop only this project's previous RoSE queues (user authorized)."""
import datetime
import json
from pathlib import Path
import socket
import subprocess

ROOT=Path(__file__).resolve().parents[2]
units=subprocess.check_output(['systemctl','--user','list-units','--state=active','--plain','--no-legend','rose*'],text=True)
selected=[line.split()[0] for line in units.splitlines() if line.strip() and 'hamster' not in line.split()[0]]
audit=dict(time=datetime.datetime.now().astimezone().isoformat(),host=socket.gethostname(),units={},checkpoints=[])
for unit in selected:
    audit['units'][unit]=subprocess.run(['systemctl','--user','cat',unit],text=True,capture_output=True).stdout
latest={}
for parent in (ROOT/'outputs',ROOT/'runs'):
    if not parent.exists():continue
    for path in parent.rglob('*.pt'):
        stat=path.stat();key=str(path.parent)
        if key not in latest or stat.st_mtime>latest[key]['mtime']:
            latest[key]=dict(path=str(path),mtime=stat.st_mtime,size=stat.st_size)
audit['checkpoints']=list(latest.values())
dest=ROOT/'outputs/hamster_colosseum/previous_jobs';dest.mkdir(parents=True,exist_ok=True)
path=dest/(datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.json');path.write_text(json.dumps(audit,indent=2))
print(json.dumps(dict(audit=str(path),stop=selected)),flush=True)
for unit in selected:
    if unit.endswith('.timer'):
        subprocess.run(['systemctl','--user','disable','--now',unit],check=True)
    else:
        subprocess.run(['systemctl','--user','stop',unit],check=True)
