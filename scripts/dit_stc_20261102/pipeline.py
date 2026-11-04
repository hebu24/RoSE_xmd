"""Durable task-specific DiT -> STC queue, optionally waiting for active MAM."""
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
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
p = argparse.ArgumentParser()
p.add_argument('--task', required=True, choices=['PickCube-v1', 'LiftPegUpright-v1', 'PokeCube-v1'])
p.add_argument('--gpu', required=True)
p.add_argument('--maniskill', type=Path, required=True)
p.add_argument('--mam-work', type=Path, required=True)
p.add_argument('--wait-mam', action='store_true')
p.add_argument('--smoke-only', action='store_true')
a = p.parse_args()
a.mam_work = a.mam_work.resolve()
work = ROOT/'outputs/dit_stc_20261102'/a.task
work.mkdir(parents=True, exist_ok=True)
lock = (work/'pipeline.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
env = {k: v for k, v in os.environ.items() if not k.startswith(('DP_', 'IP_', 'STC_'))}
env.update(CUDA_VISIBLE_DEVICES=a.gpu, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled',
           VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json', MPLCONFIGDIR=str(work/'matplotlib'))
env['PYTHONPATH'] = os.pathsep.join(map(str, [HERE/'source', HERE/'dependencies', HERE, a.maniskill.resolve()]))
state = {'task': a.task, 'gpu': a.gpu, 'supervisor_pid': os.getpid(), 'work': str(work)}
def record(status, stage, **kwargs):
    state.update(state=status, stage=stage, updated=datetime.datetime.now().astimezone().isoformat(), **kwargs)
    tmp = work/'status.tmp'
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(work/'status.json')
def run(stage, cmd, child_env=env):
    if (work/f'{stage}.done').exists():
        return
    with (work/f'{stage}.log').open('a') as log:
        log.write(json.dumps(cmd)+'\n'); log.flush()
        child = subprocess.Popen(cmd, cwd=work, env=child_env, stdout=log, stderr=subprocess.STDOUT)
        record('RUNNING', stage, pid=child.pid, argv=cmd)
        rc = child.wait()
    if rc:
        raise RuntimeError(f'{stage} exited {rc}')
    record('DONE', stage, returncode=rc)
    (work/f'{stage}.done').write_text(json.dumps(state, indent=2))

def policy(method, smoke=False):
    tag = method + ('_smoke' if smoke else '_500_md300k')
    if (work/f'{tag}.done').exists():
        return
    if (work/'runs'/tag).exists():
        raise RuntimeError(f'Refusing existing unfinished run: {tag}')
    data = a.mam_work/'data' if method == 'stc' else work/'raw_data'
    cfg = dict(env_id=a.task, exp_name=tag, seed=1, cuda=True, track=False, capture_video=False,
        demo_path=str(data/'train.h5'), eval_demo_path=str(data/'eval.h5'),
        eval_demo_metadata_path=str(data/'eval.json'), num_demos=(1 if method=='stc' else 8) if smoke else 500,
        num_eval_demos=1 if smoke else (20 if method=='stc' else 100),
        num_eval_episodes=1 if smoke else (20 if method=='stc' else 100), num_eval_envs=1,
        total_iters=2 if smoke else 300000, batch_size=128, lr=5e-5, noise_model='Transformer',
        diffusion_step_embed_dim=64, dit_hidden_dim=512, dit_num_blocks=6, dit_dim_feedforward=2048,
        unet_dims=[200,432,840], n_groups=8, obs_horizon=2, act_horizon=8, pred_horizon=16,
        max_episode_steps=220 if a.task=='LiftPegUpright-v1' else 160,
        control_mode='pd_ee_pose', obs_mode='rgb', sim_backend='physx_cpu', action_dim=7,
        eval_freq=2 if smoke else (5000 if method=='stc' else 15000),
        save_freq=2 if smoke else (5000 if method=='stc' else 10000),
        log_freq=1 if smoke else 1000, num_dataload_workers=0 if method=='stc' else 4, torch_deterministic=True)
    child_env = dict(env)
    if method == 'stc':
        cfg['action_norm_path'] = str(data/'train.h5')
    cmd = [sys.executable, str(HERE/'source'/('train_stc.py' if method=='stc' else 'train_dp.py'))]
    for k,v in cfg.items():
        flag = k.replace('_', '-')
        if isinstance(v,bool):
            cmd += ['--'+('' if v else 'no-')+flag]
        else:
            cmd += ['--'+flag]+[str(x) for x in (v if isinstance(v,list) else [v])]
    (work/f'{tag}_protocol.json').write_text(json.dumps({
        'args': cfg, 'method': method, 'world_size': 1, 'global_batch': 128,
        'source_sha256': {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.rglob('*.py')},
        'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions() if d.metadata['Name']},
        'environment': {k: child_env[k] for k in ['CUDA_VISIBLE_DEVICES','PYTHONPATH','OMP_NUM_THREADS']},
        'data': str(data/'manifest.json'),
        'differences': ['Single GPU; historical STC 4-rank global batch semantics unknown',
            'Local existing PlainConv(global max pool) implementation of resnet option',
            'Fresh data; raw DiT split shares MAM/STC source IDs, unlike prior DP640 split',
            'Synchronous evaluation; STC one env instead of historical 4 ranks x 5 envs',
            'STC uses existing flattened whole-trajectory conditioning source; MAM window/STPM shell vars are not consumed by this trainer',
            'STC uses raw proprioception offline and online, matching the existing subgoal trainer; ignores extra normalized obs/state field',
            'Bounded latest+Top3+best storage rather than deleting all but best']}, indent=2))
    run(tag, cmd, child_env)

try:
    if a.wait_mam:
        while True:
            upstream = json.loads((a.mam_work/'status.json').read_text())
            if upstream['state']=='PIPELINE_DONE':
                break
            if upstream['state']=='FAILED':
                raise RuntimeError('Upstream MAM failed; inspect before starting follow-up jobs')
            os.kill(upstream['supervisor_pid'], 0)
            record('WAITING', 'mam', upstream=str(a.mam_work/'status.json'))
            time.sleep(30)
    run('prepare_raw', [sys.executable, str(HERE/'prepare_raw.py'), '--mam-work', str(a.mam_work), '--output', str(work/'raw_data')])
    policy('dit', True)
    policy('stc', True)
    if not a.smoke_only:
        policy('dit')
        policy('stc')
    record('PIPELINE_DONE', 'complete')
except Exception as exc:
    record('FAILED', state.get('stage','startup'), error=repr(exc))
    raise
