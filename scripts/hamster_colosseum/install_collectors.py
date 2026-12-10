from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[2]
tasks=['close_box','open_drawer','close_laptop_lid','slide_block_to_target','basketball_in_hoop','reach_and_drag']
units=Path.home()/'.config/systemd/user';units.mkdir(parents=True,exist_ok=True)
for task in tasks:
    work=ROOT/'outputs/hamster_colosseum/tasks'/task;work.mkdir(parents=True,exist_ok=True)
    (units/f'rose-hamster-collect-{task}.service').write_text(f'''[Unit]
Description=RoSE Colosseum uniform NVIDIA-rendered data collection
After=graphical-session.target
[Service]
WorkingDirectory={ROOT}
ExecStart={ROOT}/.venv-colosseum/bin/python -u {ROOT}/scripts/hamster_colosseum/pipeline.py --mode collect --tasks {task}
Environment=ROSE_RENDERER=nvidia
StandardOutput=append:{work}/queue_collect.log
StandardError=append:{work}/queue_collect.log
[Install]
WantedBy=default.target
''')
subprocess.run(['systemctl','--user','daemon-reload'],check=True)
for task in tasks:subprocess.run(['systemctl','--user','enable','--now',f'rose-hamster-collect-{task}.service'],check=True)
