"""Use the audited frame cache with the deployed single-GPU trainer."""

import fcntl
import sys
from pathlib import Path

from fast_frames import cache_frames
from lerobot.scripts import lerobot_train_recovery as trainer
from lerobot.utils.import_utils import register_third_party_plugins

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "scripts/libero_paper_suite_20261104"))
from paper_eval import prepare

if __name__ == "__main__":
    register_third_party_plugins()
    native = trainer.make_dataset

    def make_dataset(cfg):
        dataset = native(cfg)
        if cfg.policy.type == "mam":
            sys.path.insert(0, str(root / "ops"))
            from mam_windows import cache_labels

            dataset = cache_labels(dataset)
        return cache_frames(dataset)

    trainer.make_dataset = make_dataset
    # Serialize full optimizer saves to limit peak shared storage during rotation.
    # Native pruning frees the old checkpoint after its replacement is committed.
    lock = None
    save = trainer.save_checkpoint
    prune = trainer.prune_checkpoints_keep

    def save_one(**kwargs):
        global lock
        cfg = kwargs["cfg"]
        if cfg.env is None or cfg.eval_freq <= 0:
            return save(**kwargs)
        lock = (Path(cfg.output_dir).parent / ".save-slot").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return save(**kwargs)
        except BaseException:
            lock.close()
            lock = None
            raise

    def finish_rotation(*args, **kwargs):
        global lock
        try:
            return prune(*args, **kwargs)
        finally:
            if lock is not None:
                lock.close()
                lock = None

    trainer.save_checkpoint = save_one
    trainer.prune_checkpoints_keep = finish_rotation
    trainer.prepare_policy_evaluation = prepare
    trainer.main()
