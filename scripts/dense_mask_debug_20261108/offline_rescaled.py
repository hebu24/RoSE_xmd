"""Read-only STPM audit: original validation split, then all held-out experts.

Run from the takeshi project root on an otherwise idle GPU. No checkpoint
selection or formal policy changes are made from these diagnostic scores.
"""
import argparse
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/dense_mask_debug_20261108/rescaled/STPM'))
import eval_offline as evaluator
from utils.data_utils import get_valid_episodes, split_train_eval_episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['PickCube-v1','LiftPegUpright-v1','PokeCube-v1'], default='PokeCube-v1')
    task = parser.parse_args().task
    base = ROOT / 'outputs/maniskill_paper_suite_20261102' / task
    out = ROOT / 'outputs/dense_mask_debug_20261108' / (task + '_rescaled_offline')
    out.mkdir(parents=True, exist_ok=False)
    repair = ROOT / 'outputs/dense_mask_debug_20261108' / (task + '_rescaled_stpm') / 'train100k'
    assert json.loads((repair.parent / 'status.json').read_text())['state'] == 'DONE'
    original_prepare = evaluator._prepare_config
    state = {'state': 'RUNNING', 'completed': [], 'purpose': 'diagnostic only; no training or model selection'}

    def record():
        state['updated'] = datetime.datetime.now().astimezone().isoformat()
        tmp = out / 'status.tmp'
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(out / 'status.json')

    try:
        state['stage'] = 'WAITING_ROLLOUT'
        record()
        deadline = time.monotonic() + 7200
        rollout = ROOT / 'outputs/dense_mask_debug_20261108' / ('PokeCube-v1_rescaled_eval' if task == 'PokeCube-v1' else 'CrossTask_rescaled_pair') / 'status.json'
        while True:
            status = json.loads(rollout.read_text())
            if status['state'] == 'DONE': break
            if status['state'] == 'FAILED': raise RuntimeError('Rollout failed; inspect before offline audit')
            if time.monotonic() > deadline: raise TimeoutError('Waiting for rollout')
            time.sleep(15)
        for split in ('validation', 'heldout_expert'):
            def prepare(args):
                cfg, dataset, ids, cameras = original_prepare(args)
                if split == 'validation':
                    train_ids, ids = split_train_eval_episodes(
                        get_valid_episodes(str(dataset)), 1 - cfg.train.val_portion,
                        seed=cfg.general.seed)
                    assert len(train_ids) == 90 and len(ids) == 10
                    assert not set(train_ids).intersection(ids)
                else:
                    assert len(ids) == 80
                return cfg, dataset, ids, cameras

            evaluator._prepare_config = prepare
            for weight in ('best',):
                name = f'{split}_{weight}'
                state['stage'] = name
                record()
                ckpt = repair / f'checkpoints/reward_{weight}.pt'
                args = argparse.Namespace(
                    config=str(repair / 'config.yaml'), checkpoint=str(ckpt),
                    dataset=str(base / 'fig4_data' / ('train.h5' if split == 'validation' else 'eval.h5')),
                    num_eval_demo=100 if split == 'validation' else 80,
                    batch_size=64, num_workers=2, device='cuda',
                    output_dir=str(out / name), progress_bar=False)
                result = evaluator.evaluate(args)
                digest = hashlib.sha256()
                with ckpt.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                        digest.update(chunk)
                result['checkpoint_sha256'] = digest.hexdigest()
                state['completed'].append(result)
                record()
        state['state'] = 'DONE'
        record()
    except BaseException as exc:
        state.update(state='FAILED', error=repr(exc))
        record()
        raise


if __name__ == '__main__':
    main()
