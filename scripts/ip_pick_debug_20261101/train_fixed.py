"""Re-run Pick IP from scratch using existing data/STPM and corrected evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT/'outputs/ip_pick_md20261028'
BASE = ROOT/'scripts/ip_pick_md20261028'
p = argparse.ArgumentParser()
p.add_argument('--tag', required=True)
p.add_argument('--execute', action='store_true')
a = p.parse_args()
if Path(a.tag).name != a.tag:
    p.error('tag must be a single path component')
work = ROOT/'outputs/ip_pick_debug_20261101'
if (work/'runs'/a.tag).exists():
    raise RuntimeError('Refusing existing run')
cfg = json.loads((OLD/'PickCube_ip500_single128_md300k_protocol.json').read_text())['args']
cfg['exp_name'] = a.tag
cmd = [sys.executable, str(HERE/'source/train_mam.py')]
for k, v in cfg.items():
    flag = k.replace('_', '-')
    if isinstance(v, bool):
        cmd += ['--'+('' if v else 'no-')+flag]
    elif v is not None:
        cmd += ['--'+flag]+[str(x) for x in (v if isinstance(v,list) else [v])]
env = {k:v for k,v in os.environ.items() if not k.startswith(('IP_', 'DP_'))}
env.update(PYTHONPATH=os.pathsep.join(map(str,[HERE,BASE/'dependencies',BASE,Path('/home/hebu/code/mam/ManiSkill')])),
           OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1',
           HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',IP_FIXED_STPM_LAYOUT='1')
print(json.dumps({'cwd':str(work),'argv':cmd,'execute':a.execute},indent=2))
if a.execute:
    protocol = {'args':cfg,'stpm_mapping_fix':True,'source_sha256':hashlib.sha256((HERE/'source/train_mam.py').read_bytes()).hexdigest(),
                'original_protocol':str(OLD/'PickCube_ip500_single128_md300k_protocol.json')}
    (work/f'{a.tag}_protocol.json').write_text(json.dumps(protocol,indent=2))
    with (work/f'{a.tag}.log').open('x') as log:
        child = subprocess.Popen(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT)
        state = {'state':'RUNNING','pid':child.pid,'argv':cmd}
        status = work/f'{a.tag}.status.json'
        status.write_text(json.dumps(state,indent=2))
        rc = child.wait()
        state.update(state='DONE' if rc==0 else 'FAILED',returncode=rc)
        status.write_text(json.dumps(state,indent=2))
        raise SystemExit(rc)
