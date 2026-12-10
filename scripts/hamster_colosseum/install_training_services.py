import argparse
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--local',action='store_true');a=p.parse_args()
units=Path.home()/'.config/systemd/user';units.mkdir(parents=True,exist_ok=True)
if a.local:
    jobs=[('rose-hamster-train-local',f'/usr/bin/python3 -u {ROOT}/scripts/hamster_colosseum/local_worker.py','local_queue')]
else:
    base=f'{ROOT}/.venv-colosseum/bin/python -u {ROOT}/scripts/hamster_colosseum/pipeline.py --mode train-eval'
    jobs=[('rose-hamster-train-gpu0',base+' --gpu 0 --tasks close_box --external-tasks slide_block_to_target basketball_in_hoop','gpu0'),
          ('rose-hamster-train-gpu1',base+' --gpu 1 --tasks reach_and_drag open_drawer --external-tasks close_laptop_lid','gpu1')]
for name,command,log in jobs:
    (units/(name+'.service')).write_text(f'''[Unit]
Description=RoSE HAMSTER Colosseum authorized training lane
After=network-online.target
[Service]
WorkingDirectory={ROOT}
ExecStart={command}
KillMode=mixed
TimeoutStopSec=180
StandardOutput=append:{ROOT}/outputs/hamster_colosseum/{log}.log
StandardError=append:{ROOT}/outputs/hamster_colosseum/{log}.log
[Install]
WantedBy=default.target
''')
subprocess.run(['systemctl','--user','daemon-reload'],check=True)
for name,_,_ in jobs:subprocess.run(['systemctl','--user','enable','--now',name+'.service'],check=True)
