"""Isolated RGB-rescale repair: two-update smoke, then original 100k STPM budget."""
import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--task', choices=['PickCube-v1', 'LiftPegUpright-v1', 'PokeCube-v1'], default='PokeCube-v1')
task = parser.parse_args().task
work = root / 'outputs/dense_mask_debug_20261108' / (task + '_rescaled_stpm')
work.mkdir(parents=True, exist_ok=False)
original = root / 'outputs/maniskill_paper_suite_20261102' / task / 'fig4_stpm/config.yaml'
trainer = root / 'scripts/dense_mask_debug_20261108/rescaled/STPM/train_STPM.py'
state = {'state': 'RUNNING', 'pid': os.getpid(), 'completed': [],
         'change': 'CLIP do_rescale=True for raw 0..255 RGB; isolated source/cache/checkpoints',
         'original_config': str(original)}


def record():
    state['updated'] = datetime.datetime.now().astimezone().isoformat()
    tmp = work / 'status.tmp'
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(work / 'status.json')


try:
    for stage in ('smoke', 'train100k'):
        cfg = OmegaConf.load(original)
        cfg.general.output_dir = str(work / stage)
        # Existing state normalization is read unchanged, never regenerated.
        assert Path(cfg.general.state_norm_path).is_file()
        assert not cfg.model.resume_training
        assert cfg.optim.total_steps == 100000 and cfg.dataloader.batch_size == 64
        if stage == 'smoke':
            cfg.train.max_steps = 2
            cfg.train.cache_frozen_features = False
            cfg.train.log_every = 1
        config_path = work / (stage + '.yaml')
        OmegaConf.save(cfg, config_path)
        command = [sys.executable, str(trainer), '--config', str(config_path)]
        state.update(stage=stage, argv=command)
        with (work / (stage + '.log')).open('x') as log:
            proc = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            state['child_pid'] = proc.pid
            record()
            rc = proc.wait()
        assert rc == 0, f'{stage} exit {rc}'
        checkpoint = work / stage / 'checkpoints/reward_final.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        expected_steps = 2 if stage == 'smoke' else 100000
        assert saved['step'] == expected_steps
        assert all(torch.isfinite(v).all() for v in saved['model'].values() if v.is_floating_point())
        state['completed'].append({'stage': stage, 'returncode': rc, 'step': saved['step'],
                                   'checkpoint': str(checkpoint), 'finite_model': True})
        del saved
        record()
    state['state'] = 'DONE'
    record()
except BaseException as exc:
    state.update(state='FAILED', error=repr(exc))
    record()
    raise
