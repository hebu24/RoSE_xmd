"""Durable, restartable task queue. Stop on failed gates; hourly agent diagnoses."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import signal
import time

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/hamster_colosseum'
SCRIPTS=ROOT/'scripts/hamster_colosseum'
ACTIVE=None
STOP=False


def evaluation_runtime(work,scripts):
    path=work/'RUNTIME.json'
    if not path.exists():return scripts
    name=json.loads(path.read_text())['runtime_id']
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in name):
        raise ValueError('Invalid isolated runtime name')
    target=scripts/'runtimes'/name
    if not (target/'evaluate.py').is_file():raise ValueError(f'Missing isolated runtime: {target}')
    return target


def stop_queue(*_):
    global STOP
    STOP=True
    if ACTIVE is not None:ACTIVE.send_signal(signal.SIGTERM)
    else:raise SystemExit(0)


def run(args,log,env=None):
    global ACTIVE
    print(json.dumps(dict(command=list(map(str,args)),time=time.time())),flush=True)
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as out:
        ACTIVE=subprocess.Popen(list(map(str,args)),cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        code=ACTIVE.wait();ACTIVE=None
        if STOP:raise SystemExit(0)
        if code:raise subprocess.CalledProcessError(code,args)


def main():
    signal.signal(signal.SIGTERM,stop_queue)
    p=argparse.ArgumentParser();p.add_argument('--tasks',nargs='+',required=True);p.add_argument('--gpu',default='0')
    p.add_argument('--mode',choices=['collect','train-eval','all'],default='all')
    p.add_argument('--external-tasks',nargs='*',default=[])
    p.add_argument('--steps',type=int,default=50000);p.add_argument('--random-steps',type=int,default=25000)
    p.add_argument('--microbatch',type=int,default=64);a=p.parse_args()
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=a.gpu
    sim=['bash',SCRIPTS/'run_sim.sh'];python=ROOT/'.venv-colosseum/bin/python';hp=ROOT/'.venv-hamster/bin/python'
    for task in a.tasks+a.external_tasks:
        stride=1 if task=='open_drawer' else 4
        work=BASE/'tasks'/task;work.mkdir(parents=True,exist_ok=True)
        data=BASE/'data'/task/'train'
        def status(stage):
            (work/f'status_{a.mode}.json').write_text(json.dumps(dict(task=task,stage=stage,time=time.time(),pid=os.getpid())))
        if a.mode in ('all','collect'):
            status('replay_gate_data')
            run(sim+[SCRIPTS/'collect.py','--task',task,'--output',data,'--count','30','--success-count','1'],work/'collect.log',env)
            demo=sorted(data.glob('*.h5'))[0]
            status('replay_gate')
            run(sim+[SCRIPTS/'replay.py','--task',task,'--demo',demo,'--output',work/'replay.json','--stride',stride],work/'replay.log',env)
            status('collecting')
            run(sim+[SCRIPTS/'collect.py','--task',task,'--output',data,'--count','500','--success-count','100'],work/'collect.log',env)
            (work/'TRAIN_READY.json').write_text(json.dumps(dict(task=task,time=time.time())))
            for split,start,count in [('val',10000,20),('test',20000,50)]:
                inputs=BASE/'data'/task/split
                run(sim+[SCRIPTS/'collect.py','--task',task,'--output',inputs,'--initial-only','--start',start,'--count',count],work/f'collect_{split}.log',env)
            status('data_ready')
            (work/'DATA_READY.json').write_text(json.dumps(dict(task=task,time=time.time())))
        if a.mode=='collect':continue
        if task in a.external_tasks:
            while not (work/'policy/UPLOAD_READY.json').exists():
                status('waiting_local_policy_upload');time.sleep(30)
        else:
            while not (data/'DATA_DONE.json').exists() or json.loads((data/'DATA_DONE.json').read_text()).get('successful_demos',0)<100:
                status('waiting_data');time.sleep(30)
            status('training')
            run([python,SCRIPTS/'train.py','--data',data,'--output',work/'policy','--steps',a.steps,'--random-steps',a.random_steps,
                 '--microbatch',a.microbatch,'--stride',stride],work/'train.log',env)
        while not (BASE/'setup/READY').exists():
            status('waiting_planner_weights');time.sleep(30)
        while not (work/'DATA_READY.json').exists():
            status('waiting_evaluation_scenes');time.sleep(30)
        status('planner_cache')
        for split in ('val','test'):
            run([hp,SCRIPTS/'cache_plans.py','--inputs',BASE/'data'/task/split,'--output',work/'plans'/split,
                 '--checkpoint',ROOT/'third_party/3D_HAMSTER/ckpt'],work/f'planner_{split}.log',env)
        status('validation')
        runtime=evaluation_runtime(work,SCRIPTS)
        for variant in ('random','specific'):
            run(sim+[runtime/'evaluate.py','--task',task,'--checkpoint',work/'policy'/f'{variant}.pt',
                     '--plans',work/'plans/val','--inputs',BASE/'data'/task/'val','--output',work/'evaluation'/f'val_{variant}',
                     '--start',10000,'--count',20],work/f'eval_val_{variant}.log',env)
        # Both stage checkpoints were declared before training; final evaluation
        # verifies validation completion/hashes and freezes this protocol.
        status('final_evaluation')
        run([python,SCRIPTS/'final_eval.py','--task',task,'--gpu',a.gpu],work/'final_eval.log',env)
        run([python,SCRIPTS/'report.py'],work/'report.log',env)
        status('nominal_complete')


if __name__=='__main__':main()
