"""4070 training lane; large upstream model and simulation stay on takeshi."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import signal
import time

ROOT=Path(__file__).resolve().parents[2]
REMOTE='/home/hebu/code/RoSE_xmd'
BASE=ROOT/'outputs/hamster_colosseum'
PY='/tmp/rose_xmd_fresh.UrBvll/repo/.venv/bin/python'
ACTIVE=None
STOP=False


def stop_queue(*_):
    global STOP
    STOP=True
    if ACTIVE is not None:ACTIVE.send_signal(signal.SIGTERM)
    else:raise SystemExit(0)


def main():
    global ACTIVE
    signal.signal(signal.SIGTERM,stop_queue)
    parser=argparse.ArgumentParser()
    parser.add_argument('--tasks',nargs='+',default=['slide_block_to_target','close_laptop_lid'])
    args=parser.parse_args()
    for task in args.tasks:
        work=BASE/'tasks'/task;work.mkdir(parents=True,exist_ok=True)
        ready=f'{REMOTE}/outputs/hamster_colosseum/data/{task}/train/DATA_DONE.json'
        def data_ready():
            result=subprocess.run(['ssh','-o','ConnectTimeout=15','takeshi','cat '+ready],capture_output=True,text=True)
            return result.returncode==0 and json.loads(result.stdout).get('successful_demos',0)>=100
        while not data_ready():
            (work/'status_local.json').write_text(json.dumps(dict(stage='waiting_remote_data',time=time.time())))
            time.sleep(30)
        if shutil.disk_usage(ROOT).free<5*1024**3:raise RuntimeError('Local disk <5GB before dataset copy; inspect before training')
        data=BASE/'data'/task/'train';data.mkdir(parents=True,exist_ok=True)
        subprocess.run(['rsync','-az',f'takeshi:{REMOTE}/outputs/hamster_colosseum/data/{task}/train/',str(data)+'/'],check=True)
        if len(list(data.glob('*.h5')))<100:raise RuntimeError('Incomplete local dataset transfer')
        (work/'status_local.json').write_text(json.dumps(dict(stage='training',time=time.time())))
        env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']='0'
        with (work/'train.log').open('a') as log:
            command=[PY,str(ROOT/'scripts/hamster_colosseum/train.py'),'--data',str(data),'--output',str(work/'policy'),
                     '--microbatch','64','--workers','4']
            ACTIVE=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            code=ACTIVE.wait();ACTIVE=None
            if STOP:raise SystemExit(0)
            if code:raise subprocess.CalledProcessError(code,command)
        dest=f'takeshi:{REMOTE}/outputs/hamster_colosseum/tasks/{task}/policy/'
        subprocess.run(['rsync','-az',str(work/'policy')+'/',dest],check=True)
        hashes={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (work/'policy').glob('*.pt')}
        remote_hash=subprocess.check_output(['ssh','takeshi',f'cd {REMOTE}/outputs/hamster_colosseum/tasks/{task}/policy && sha256sum *.pt'],text=True)
        for line in remote_hash.splitlines():
            digest,name=line.split()
            if hashes[name]!=digest:raise RuntimeError('Checkpoint transfer mismatch')
        marker=work/'policy/UPLOAD_READY.json';marker.write_text(json.dumps(dict(task=task,sha256=hashes,time=time.time())))
        subprocess.run(['rsync','-az',str(marker),dest],check=True)
        (work/'status_local.json').write_text(json.dumps(dict(stage='uploaded_for_remote_evaluation',time=time.time(),sha256=hashes),indent=2))
        print(json.dumps(dict(task=task,status='trained_and_uploaded')),flush=True)


if __name__=='__main__':main()
