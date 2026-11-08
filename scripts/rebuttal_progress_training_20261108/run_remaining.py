"""Run the two remaining curriculum experiments sequentially on the selected GPU."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/rebuttal_progress_training_20261108'
CONDITIONS = ['clean'] + [f'{mode}:{sigma}' for mode in ['reference', 'stpm']
                          for sigma in ['.02', '.05', '.1', '.2']] + ['astra']


def write_status(record):
    temporary = OUT / 'remaining_status.tmp'
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(OUT / 'remaining_status.json')


def main():
    py = str(ROOT / '.venv/bin/python')
    scripts = ROOT / 'scripts/rebuttal_progress_training_20261108'
    for task in ['PickCube-v1', 'LiftPegUpright-v1']:
        for stage in ['train', 'eval']:
            destination = OUT / stage / task
            if stage == 'train':
                cmd = [py, '-u', str(scripts / 'train.py'), '--task', task,
                       '--output', str(destination), '--steps', '10000', '--batch', '128', '--workers', '4']
            else:
                cmd = [py, '-u', str(scripts / 'evaluate_trained.py'), '--task', task,
                       '--output', str(destination), '--envs', '25', '--episodes', '50',
                       '--conditions', *CONDITIONS, '--astra',
                       str(ROOT / 'outputs/rebuttal_progress_20261108/astra_references.json')]
            with (OUT / f'{task}_{stage}.log').open('x') as log:
                child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                write_status(dict(state='RUNNING', task=task, stage=stage, pid=child.pid,
                                  gpu=os.environ['CUDA_VISIBLE_DEVICES'], command=cmd))
                code = child.wait()
            if code:
                write_status(dict(state='FAILED', task=task, stage=stage, returncode=code))
                raise SystemExit(code)
    write_status(dict(state='COMPLETE'))


if __name__ == '__main__':
    main()
