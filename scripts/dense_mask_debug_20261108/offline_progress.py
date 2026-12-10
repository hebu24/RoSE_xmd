"""Read-only STPM audit: original validation split, then all held-out experts.

Run from the takeshi project root on an otherwise idle GPU. No checkpoint
selection or formal policy changes are made from these diagnostic scores.
"""
import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/dit_stc_20261102/STPM'))
import eval_offline as evaluator
from utils.data_utils import get_valid_episodes, split_train_eval_episodes


def main():
    base = ROOT / 'outputs/maniskill_paper_suite_20261102/PokeCube-v1'
    out = ROOT / 'outputs/dense_mask_debug_20261108/PokeCube-v1_offline_progress'
    out.mkdir(parents=True, exist_ok=False)
    original_prepare = evaluator._prepare_config
    state = {'state': 'RUNNING', 'completed': [], 'purpose': 'diagnostic only; no training or model selection'}

    def record():
        state['updated'] = datetime.datetime.now().astimezone().isoformat()
        tmp = out / 'status.tmp'
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(out / 'status.json')

    try:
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
            for weight in ('best', 'final'):
                name = f'{split}_{weight}'
                state['stage'] = name
                record()
                ckpt = base / f'fig4_stpm/checkpoints/reward_{weight}.pt'
                args = argparse.Namespace(
                    config=str(base / 'fig4_stpm/config.yaml'), checkpoint=str(ckpt),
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
