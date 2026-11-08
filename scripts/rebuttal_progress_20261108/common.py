"""Shared frozen-checkpoint and held-out-source selection for progress evaluation."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TASKS = ['PickCube-v1', 'LiftPegUpright-v1', 'PokeCube-v1']

def task_paths(task):
    if task == 'PickCube-v1':
        work = ROOT / 'outputs/ip_pick_md20261028'
        name = 'PickCube_ip500_single128_md300k'
        weight = 'latest.pt'
    else:
        work = ROOT / 'outputs/mam_lift_poke_20261101' / task
        name = f'{task}_mam500_single128_md300k'
        weight = 'top_130000.pt' if task == 'LiftPegUpright-v1' else 'latest.pt'
    return work, work / f'{name}_protocol.json', work / 'runs' / name / 'checkpoints' / weight

def selected_episodes(task, count=50):
    work, _, _ = task_paths(task)
    meta = json.loads((work / 'data/eval.json').read_text())
    episodes = [x for x in meta['episodes'] if x.get('mask_type') == '3D_points'
                and abs(float(x.get('retain_ratio', 0)) - .2) < 1e-8]
    episodes.sort(key=lambda x: int(x['source_episode_id']))
    indices = np.random.default_rng(1).choice(len(episodes), 50, replace=False)
    selected = [episodes[i] for i in sorted(indices)][:count]
    assert len({x['source_episode_id'] for x in selected}) == count
    return selected

def seed_of(episode):
    return int(episode.get('reset_kwargs', {}).get('seed', episode['episode_seed']))
