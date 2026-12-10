"""Independent full-budget Poke dense-mask rerun, retaining the full eval history."""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--task', choices=['PickCube-v1','LiftPegUpright-v1','PokeCube-v1'], default='PokeCube-v1')
parser.add_argument('--gpu', default='1')
parser.add_argument('--run', choices=['fig4_3D_points_0p5','fig4_3D_points_0p2','fig4_3D_points_7of15'], default='fig4_3D_points_0p5')
options = parser.parse_args()
here = root / 'scripts/maniskill_paper_suite_20261102'
dit = root / 'scripts/dit_stc_20261102'
debug = root / 'scripts/dense_mask_debug_20261108'
base = root / 'outputs/maniskill_paper_suite_20261102' / options.task
suffix = '' if options.run == 'fig4_3D_points_0p5' else '_' + options.run
work = root / 'outputs/dense_mask_debug_20261108' / (options.task + '_rescaled_policy' + suffix)
work.mkdir(parents=True, exist_ok=False)
repair = root / 'outputs/dense_mask_debug_20261108' / (options.task + '_rescaled_stpm')
assert json.loads((repair / 'status.json').read_text())['state'] == 'DONE'
original = base / (options.run + '_protocol.json')
protocol = json.loads(original.read_text())
cfg = protocol['args'].copy()
cfg.update(exp_name=options.run + '_rescaled',
           stpm_ckpt_path=str(repair / 'train100k/checkpoints/reward_best.pt'),
           stpm_config_path=str(repair / 'train100k/config.yaml'),
           num_eval_envs=4, num_dataload_workers=4)
assert cfg['total_iters'] == 100000 and cfg['batch_size'] == 64 and cfg['lr'] == 1e-4
assert cfg['num_eval_episodes'] == 80 and cfg['eval_freq'] == 5000
env = {k: v for k, v in os.environ.items() if not k.startswith(('ROSE_', 'IP_', 'DP_', 'STC_'))}
env.update(CUDA_VISIBLE_DEVICES=options.gpu, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled',
           PYTHONUNBUFFERED='1', VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',
           PYTHONPATH=':'.join(map(str, [debug/'rescaled', here/'source', dit/'source',
                                       here/'dependencies', here, dit, root.parent/'ManiSkill'])))
cmd = [sys.executable, str(debug/'train_policy_rescaled.py')]
for key, value in cfg.items():
    if isinstance(value, bool):
        cmd.append('--' + ('' if value else 'no-') + key.replace('_', '-'))
    elif value is not None:
        cmd += ['--' + key.replace('_', '-')] + [str(x) for x in (value if isinstance(value, list) else [value])]
sources = [here/'source/train_single.py', debug/'train_policy_rescaled.py',
           debug/'rescaled/STPM/models/clip_encoder.py', debug/'rescaled/STPM/models/stpm_encoder.py']
protocol.update(args=cfg, original_protocol=str(original),
                source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                environment={k:env[k] for k in ['PYTHONPATH','OMP_NUM_THREADS','MKL_NUM_THREADS']},
                notes=protocol.get('notes', []) + ['Independent restart from seed1; same policy budget/data; corrected STPM best chosen by original validation. Full20x80 evaluation history; do not replace original results.'])
(work/'protocol.json').write_text(json.dumps(protocol, indent=2))
state = {'state':'RUNNING', 'pid':os.getpid(), 'argv':cmd, 'stage':'train100k'}
def record():
    state['updated'] = datetime.datetime.now().astimezone().isoformat()
    tmp = work/'status.tmp'; tmp.write_text(json.dumps(state, indent=2)); tmp.replace(work/'status.json')
try:
    with (work/'train.log').open('x') as log:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
        state['child_pid'] = proc.pid; record(); rc = proc.wait()
    state['returncode'] = rc
    assert rc == 0, f'Policy exited {rc}'
    metrics = work/'runs'/cfg['exp_name']/'eval_metrics.jsonl'
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert [r['iteration'] for r in rows] == list(range(5000,100001,5000))
    state.update(state='DONE', eval_points=len(rows), top3_sr=sum(sorted(r['success_once'] for r in rows)[-3:])/3)
    record()
except BaseException as exc:
    state.update(state='FAILED', error=repr(exc)); record(); raise
