"""Collect fresh successful solver trajectories, with explicit seed and attempt bounds."""
import argparse
import json
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument('--task', required=True, choices=['LiftPegUpright-v1', 'PokeCube-v1'])
p.add_argument('--output', type=Path, required=True)
p.add_argument('--count', type=int, default=640)
p.add_argument('--start-seed', type=int, default=290000)
p.add_argument('--numpy-compat', type=Path)
a = p.parse_args()
if a.numpy_compat:
    sys.path.insert(0, str(a.numpy_compat.resolve()))
import numpy as np
import mplib
from mani_skill.examples.motionplanning.panda import run
if not hasattr(mplib, 'Pose'):
    mplib.Pose = lambda pose: np.concatenate([pose.p, pose.q])
a.output.mkdir(parents=True, exist_ok=False)
(a.output/'request.json').write_text(json.dumps(vars(a), default=str, indent=2))
original = run.MP_SOLUTIONS[a.task]
attempts = 0

def bounded(env, seed, **kwargs):
    global attempts
    attempts += 1
    if attempts > a.count * 20:
        raise SystemExit('Exceeded collection attempt budget')
    return original(env, seed=seed, **kwargs)

run.MP_SOLUTIONS[a.task] = bounded
sys.argv = ['collect', '-e', a.task, '-n', str(a.count), '--only-count-success',
    '--sim-backend', 'cpu', '--record-dir', str(a.output), '--traj-name', 'trajectory']
args = run.parse_args()
run._main(args, start_seed=a.start_seed)

(a.output/"complete.json").write_text(json.dumps({"task":a.task,"count":a.count,"start_seed":a.start_seed,"attempts":attempts},indent=2))
