from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[2]
units=Path.home()/'.config/systemd/user';units.mkdir(parents=True,exist_ok=True)
(units/'rose-hamster-hourly.service').write_text(f'''[Unit]
Description=Continue HAMSTER Colosseum experiments in the authorized Codex thread
After=network-online.target
[Service]
Type=oneshot
WorkingDirectory={ROOT}
ExecStart=/usr/bin/python3 {ROOT}/scripts/hamster_colosseum/hourly.py
TimeoutStartSec=120
''')
(units/'rose-hamster-hourly.timer').write_text('''[Unit]
Description=Hourly HAMSTER Colosseum training and evaluation maintenance
[Timer]
OnCalendar=*-*-* *:00:00 Asia/Shanghai
Persistent=true
AccuracySec=1min
Unit=rose-hamster-hourly.service
[Install]
WantedBy=timers.target
''')
subprocess.run(['systemctl','--user','daemon-reload'],check=True)
subprocess.run(['systemctl','--user','enable','--now','rose-hamster-hourly.timer'],check=True)
subprocess.run(['systemctl','--user','list-timers','rose-hamster-hourly.timer','--no-pager'],check=True)
