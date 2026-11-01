"""Durable fresh-data DP pipeline: collect, replay, validate, smoke, train.

Each stage has its own log and completion marker. Existing unfinished outputs
are never overwritten. After a failure inspect the stage and use a new output
name (or explicitly repair the interrupted stage) before retrying.
"""
import argparse
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
p=argparse.ArgumentParser()
p.add_argument('--task',required=True,choices=['LiftPegUpright-v1','PokeCube-v1'])
p.add_argument('--maniskill',required=True,type=Path)
p.add_argument('--gpu',default='0')
p.add_argument('--name',default='fresh640_seed290000_20261029')
p.add_argument('--numpy-compat',type=Path)
p.add_argument('--source-raw',type=Path,help='Use already collected raw joint-position trajectories')
p.add_argument('--smoke-only',action='store_true',help='Test training against existing 100-demo data; no collection')
a=p.parse_args()
if Path(a.name).name!=a.name: p.error('name must be a single path component')
work=ROOT/'outputs/baselines/md20261028'/a.name/a.task
work.mkdir(parents=True,exist_ok=True)
lock=(work/'pipeline.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env={k:v for k,v in os.environ.items() if not k.startswith('DP_')}
env.update(CUDA_VISIBLE_DEVICES=a.gpu,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
    WANDB_MODE='disabled',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
    MPLCONFIGDIR=str(work/'matplotlib'),VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
env['PYTHONPATH']=os.pathsep.join(map(str,[ROOT/'artifacts/baselines/source/overlay',
    ROOT/'artifacts/baselines/dependencies_remote',a.maniskill.resolve()]))
py=sys.executable
status={'task':a.task,'gpu':a.gpu,'work':str(work),'supervisor_pid':os.getpid()}
def stage(name,cmd):
    if (work/f'{name}.done').exists(): return
    status.update(stage=name,state='RUNNING',updated=datetime.datetime.now().astimezone().isoformat(),argv=cmd)
    with (work/f'{name}.log').open('a') as log:
        log.write('\n'+json.dumps(cmd)+'\n');log.flush()
        proc=subprocess.Popen(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT)
        status['pid']=proc.pid
        (work/'status.json').write_text(json.dumps(status,indent=2))
        rc=proc.wait()
    status.update(state='DONE' if rc==0 else 'FAILED',returncode=rc)
    (work/'status.json').write_text(json.dumps(status,indent=2))
    if rc: raise SystemExit(f'{name} failed: see {work}/{name}.log')
    (work/f'{name}.done').write_text(json.dumps(status,indent=2))

def train(data,smoke=False):
    name='smoke' if smoke else 'dp500_md300k'
    if (work/'runs'/name).exists() and not (work/f'{name}.done').exists():
        raise RuntimeError(f'Refusing to overwrite unfinished run {name}')
    horizon=220 if a.task=='LiftPegUpright-v1' else 160
    args=dict(env_id=a.task,exp_name=name,seed=1,demo_path=str(data/'train.h5'),
        eval_demo_path=str(data/'eval.h5'),eval_demo_metadata_path=str(data/'eval.json'),
        num_demos=2 if smoke else 500,num_eval_demos=2 if smoke else 100,
        num_eval_episodes=2 if smoke else 100,num_eval_envs=1,total_iters=2 if smoke else 300000,
        batch_size=128,lr=5e-5,noise_model='Unet',unet_dims=[200,432,840],n_groups=8,
        diffusion_step_embed_dim=64,dit_hidden_dim=512,dit_num_blocks=6,dit_dim_feedforward=2048,
        obs_mode='rgb',action_dim=7,control_mode='pd_ee_pose',sim_backend='physx_cpu',
        max_episode_steps=horizon,obs_horizon=2,act_horizon=8,pred_horizon=16,
        eval_freq=2 if smoke else 15000,save_freq=2 if smoke else 10000,
        log_freq=1 if smoke else 1000,num_dataload_workers=4,
        torch_deterministic=True,track=False,capture_video=False)
    cmd=[py,str(HERE/'source/train_dp.py')]
    for k,v in args.items():
        flag=k.replace('_','-')
        if isinstance(v,bool): cmd+=['--'+('' if v else 'no-')+flag]
        else: cmd+=['--'+flag]+[str(x) for x in (v if isinstance(v,list) else [v])]
    (work/f'{name}_protocol.json').write_text(json.dumps({'args':args,'environment':{k:env[k] for k in ('CUDA_VISIBLE_DEVICES','PYTHONPATH','OMP_NUM_THREADS','MKL_NUM_THREADS','VK_ICD_FILENAMES')},
        'visual_encoder':'PlainConv(global max pool); local implementation of resnet option',
        'evaluation':'synchronous, 1 CPU environment, 100 held-out resets; no original external worker',
        'source_sha256':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
            for directory in [HERE,ROOT/'artifacts/baselines/dependencies_remote',ROOT/'artifacts/baselines/source/overlay']
            for f in directory.rglob('*.py')},'simulator_sha256':{str(f.relative_to(a.maniskill)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.maniskill/'mani_skill').rglob('*.py')},
        'package_versions':{d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']},
        'data_manifest':str(data/'manifest.json')},indent=2))
    stage(name,cmd)

if a.smoke_only:
    train(ROOT/'tmp/maniskill/paper/debug/data'/a.task,True)
else:
    rawdir=work/'raw'
    cmd=[py,str(HERE/'collect.py'),'--task',a.task,'--output',str(rawdir),'--count','640','--start-seed','290000']
    if a.numpy_compat: cmd+=['--numpy-compat',str(a.numpy_compat.resolve())]
    if a.source_raw:
        raw=a.source_raw.resolve()
        if not raw.exists() or not raw.with_suffix('.json').exists(): raise FileNotFoundError(raw)
    else:
        stage('collect',cmd)
        raw=rawdir/a.task/'motionplanning/trajectory.h5'
    replay_path=raw.with_name('trajectory.rgb.pd_ee_pose.physx_cpu.h5')
    if replay_path.exists() and not (work/'replay.done').exists():
        raise RuntimeError(f'Refusing to overwrite unfinished replay: {replay_path}')
    stage('replay',[py,str(HERE/'replay.py'),'--traj-path',str(raw),'--obs-mode','rgb',
        '--target-control-mode','pd_ee_pose','--sim-backend','physx_cpu','--save-traj','--num-envs','4'])
    data=work/'data'
    stage('split',[py,str(HERE/'split.py'),str(raw.with_name('trajectory.rgb.pd_ee_pose.physx_cpu.h5')),str(data)])
    train(data,True)
    train(data)
status.update(state='PIPELINE_DONE')
(work/'status.json').write_text(json.dumps(status,indent=2))
