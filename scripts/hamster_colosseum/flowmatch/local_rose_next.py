"""Continue on4070 only after the current job's remote upload is verified."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import local_rose_worker as worker

ACTIVE=None
STOP=False


def stop(*_):
    global STOP
    STOP=True
    if ACTIVE is None:raise SystemExit(0)
    ACTIVE.send_signal(signal.SIGTERM)


def main():
    global ACTIVE
    parser=argparse.ArgumentParser()
    parser.add_argument('--previous',default='close_laptop_lid')
    parser.add_argument('--task',default='close_box')
    parser.add_argument('--wait-service',default='rose-hamster-paired-rose-local.service')
    parser.add_argument('--status-name',default='status_local_next.json')
    parser.add_argument('--release-previous-projection',action='store_true')
    args=parser.parse_args()
    assert args.previous in ('close_laptop_lid','close_box','slide_block_to_target','reach_and_drag','basketball_in_hoop')
    assert args.task in ('close_box','slide_block_to_target','reach_and_drag','basketball_in_hoop','open_drawer') and args.task!=args.previous
    assert Path(args.status_name).name==args.status_name
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    previous=worker.BASE/'tasks'/args.previous/'rose'
    status=worker.BASE/args.status_name
    while subprocess.run(['systemctl','--user','is-active','--quiet',args.wait_service]).returncode==0 or not (previous/'UPLOAD_READY.json').exists():
        status.write_text(json.dumps(dict(stage='waiting_previous_upload',previous=args.previous,next_task=args.task,time=time.time())))
        time.sleep(30)
    receipt=json.loads((previous/'UPLOAD_READY.json').read_text())
    assert receipt['task']==args.previous
    remote=f'{worker.REMOTE}/outputs/hamster_colosseum/flowmatch/tasks/{args.previous}/rose'
    actual=subprocess.check_output(['ssh','takeshi',f'cd {remote} && sha256sum *.pt'],text=True)
    hashes={name:sha for sha,name in (line.split() for line in actual.splitlines())}
    assert hashes==receipt['sha256']
    assert json.loads(subprocess.check_output(['ssh','takeshi','cat',remote+'/UPLOAD_READY.json']))==receipt
    # Only the redundant local optimizer checkpoint is released, after verifying
    # both copies. Both stage checkpoints, all logs and remote weights remain.
    latest=previous/'latest.pt'
    if latest.exists():
        assert hashlib.sha256(latest.read_bytes()).hexdigest()==hashes['latest.pt']
        audit=dict(local=str(latest),remote=remote+'/latest.pt',sha256=hashes['latest.pt'],bytes=latest.stat().st_size,time=time.time())
        (previous/'REMOTE_ONLY_LATEST.json').write_text(json.dumps(audit,indent=2))
        latest.unlink()
    if args.release_previous_projection:
        subprocess.run([sys.executable,str(Path(__file__).with_name('release_local_projection.py')),
                        '--task',args.previous],check=True,cwd=worker.ROOT)
    status.write_text(json.dumps(dict(stage='running_worker',task=args.task,time=time.time())))
    ACTIVE=subprocess.Popen([sys.executable,str(Path(__file__).with_name('local_rose_worker.py')),'--task',args.task],cwd=worker.ROOT)
    code=ACTIVE.wait();ACTIVE=None
    if STOP:raise SystemExit(0)
    if code:raise RuntimeError(f'Queued {args.task} worker exited {code}')
    status.write_text(json.dumps(dict(stage='uploaded',task=args.task,time=time.time())))


if __name__=='__main__':main()
