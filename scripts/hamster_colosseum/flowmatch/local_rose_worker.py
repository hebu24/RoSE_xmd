"""One explicitly delegated shared-data RoSE job on the local 4070."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
REMOTE = '/home/hebu/code/RoSE_xmd'
PY = '/tmp/rose_xmd_fresh.UrBvll/repo/.venv/bin/python'
BASE = ROOT/'outputs/hamster_colosseum/flowmatch'
ACTIVE = None
STOP = False


def stop(*_):
    global STOP
    STOP = True
    if ACTIVE is not None:
        ACTIVE.send_signal(signal.SIGTERM)
    else:
        raise SystemExit(0)


def main():
    global ACTIVE
    p = argparse.ArgumentParser(); p.add_argument('--task', required=True); a = p.parse_args()
    assert a.task in ('close_laptop_lid', 'close_box', 'slide_block_to_target', 'reach_and_drag', 'basketball_in_hoop', 'open_drawer')
    work = BASE/'tasks'/a.task; work.mkdir(parents=True, exist_ok=True)
    lock = (BASE/'local_rose.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    remote_base = f'{REMOTE}/outputs/hamster_colosseum/flowmatch'
    claim = json.loads(subprocess.check_output(['ssh', 'takeshi', 'cat', f'{remote_base}/tasks/{a.task}/EXTERNAL_ROSE.json']))
    assert claim['host'] == 'local4070' and claim['task'] == a.task
    completed = work/'rose/UPLOAD_READY.json'
    if completed.exists():
        check = subprocess.run(['ssh','takeshi','cat',f'{remote_base}/tasks/{a.task}/rose/UPLOAD_READY.json'],capture_output=True,text=True)
        if check.returncode == 0:
            assert json.loads(check.stdout) == json.loads(completed.read_text())
            print(json.dumps(dict(task=a.task,status='already_uploaded')),flush=True)
            return
    data = BASE/'rose_inputs'/a.task; data.mkdir(parents=True, exist_ok=True)
    remote_bytes=int(subprocess.check_output(['ssh','takeshi','du','-sb',f'{remote_base}/rose_inputs/{a.task}']).split()[0])
    present_bytes=sum(p.stat().st_size for p in data.glob('*.h5'))
    required_bytes=max(0,remote_bytes-present_bytes)+int(2.5*1024**3)
    if shutil.disk_usage(ROOT).free < required_bytes:
        raise RuntimeError(f'Need{required_bytes/1024**3:.2f}GiB free for projection plus atomic checkpoint reserve')
    subprocess.run(['rsync', '-az', f'takeshi:{remote_base}/rose_inputs/{a.task}/', str(data)+'/'], check=True)
    manifest = json.loads((data/'PROJECTION.json').read_text())
    assert len(manifest['records']) == len(list(data.glob('*.h5'))) == 100
    for row in manifest['records']:
        assert hashlib.sha256((data/row['file']).read_bytes()).hexdigest() == row['projected_sha256']
    def status(stage):
        (work/'status_local.json').write_text(json.dumps(dict(stage=stage,time=time.time(),task=a.task)))
    status('paired_rose_training')
    out = work/'rose'
    with (work/'train_rose.log').open('a') as log:
        ACTIVE = subprocess.Popen([PY, str(ROOT/'scripts/hamster_colosseum/train.py'), '--data',str(data),
            '--output',str(out),'--microbatch','64','--workers','4',
            '--stride','1' if a.task=='open_drawer' else '4'],cwd=ROOT,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=log,stderr=subprocess.STDOUT)
        code = ACTIVE.wait(); ACTIVE = None
    if STOP: raise SystemExit(0)
    if code: raise RuntimeError(f'Local RoSE trainer exited {code}')
    assert json.loads((out/'TRAINING_DONE.json').read_text())['step'] == 50000
    shutil.copy2(data/'PROJECTION.json', out/'SHARED_DATA_PROJECTION.json')
    dest = f'takeshi:{remote_base}/tasks/{a.task}/rose/'
    status('uploading')
    subprocess.run(['rsync','-az',str(out)+'/',dest],check=True)
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.pt')}
    actual = subprocess.check_output(['ssh','takeshi',f'cd {remote_base}/tasks/{a.task}/rose && sha256sum *.pt'],text=True)
    assert {name:digest for digest,name in (line.split() for line in actual.splitlines())} == hashes
    marker = out/'UPLOAD_READY.json'
    marker.write_text(json.dumps(dict(task=a.task,sha256=hashes,time=time.time(),shared_projection=manifest)))
    subprocess.run(['rsync','-az',str(marker),dest],check=True)
    status('uploaded_for_remote_evaluation')


if __name__ == '__main__':
    main()
