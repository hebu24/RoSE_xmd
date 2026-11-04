"""Replay saved ManiSkill arguments in a new directory; dry-run by default."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--trainer', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    protocol, trainer, output = (x.resolve() for x in (a.protocol, a.trainer, a.output))
    cfg = json.loads(protocol.read_text())
    if output.exists():
        p.error('Output already exists; choose a new directory: ' + str(output))
    if not trainer.is_file():
        p.error('Missing trainer: ' + str(trainer))
    for key, value in cfg['args'].items():
        if key.endswith('_path') and value and not Path(value).is_file():
            p.error(f'Missing input {key}: {value}; use the original host/protocol')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('IP_', 'DP_', 'STC_'))}
    env.update(cfg['environment'])
    for folder in env.get('PYTHONPATH', '').split(os.pathsep):
        if folder and not Path(folder).is_dir():
            p.error('Missing recorded PYTHONPATH directory: ' + folder)
    env.update(CUDA_VISIBLE_DEVICES=a.gpu, PYTHONUNBUFFERED='1', MKL_NUM_THREADS='4',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled',
               VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    cmd = [sys.executable, str(trainer)]
    for key, value in cfg['args'].items():
        flag = key.replace('_', '-')
        if isinstance(value, bool):
            cmd.append('--' + ('' if value else 'no-') + flag)
        elif value is not None:
            cmd.extend(['--' + flag] + [str(x) for x in (value if isinstance(value, list) else [value])])
    launch = {'argv': cmd, 'cwd': str(output), 'protocol': str(protocol), 'args': cfg['args'],
              'trainer_sha256': hashlib.sha256(trainer.read_bytes()).hexdigest(),
              'environment': {k: env[k] for k in ['CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'OMP_NUM_THREADS']},
              'note': 'Saved arguments unchanged; current trainer hash recorded separately.'}
    print(json.dumps(launch, indent=2), flush=True)
    print(shlex.join(cmd), flush=True)
    if not a.execute:
        return
    output.mkdir(parents=True, exist_ok=False)
    (output / 'launch.json').write_text(json.dumps(launch, indent=2) + '\n')
    status = output / 'status.json'
    with (output / 'train.log').open('x') as log:
        proc = subprocess.Popen(cmd, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT)
        status.write_text(json.dumps({'state': 'RUNNING', 'pid': proc.pid, 'supervisor_pid': os.getpid()}))
        rc = proc.wait()
    status.write_text(json.dumps({'state': 'DONE' if rc == 0 else 'FAILED', 'returncode': rc,
                                 'finished_at': datetime.datetime.now().astimezone().isoformat()}))
    raise SystemExit(rc)


if __name__ == '__main__':
    main()
