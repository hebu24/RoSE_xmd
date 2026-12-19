"""Run the deployed recovery trainer with preloaded numeric MAM reference columns."""
from pathlib import Path
import sys

from lerobot.scripts import lerobot_train_recovery as trainer
from lerobot.utils.import_utils import register_third_party_plugins
from mam_windows import cache_labels

root = Path('/home/buh/rose-paper-dec10')
sys.path.insert(0, str(root/'scripts/libero_paper_suite_20261104'))
from paper_eval import prepare

make_native_dataset = trainer.make_dataset
def make_dataset(cfg):
    assert cfg.policy.type == 'mam'
    return cache_labels(make_native_dataset(cfg))

if __name__ == '__main__':
    register_third_party_plugins()
    trainer.make_dataset = make_dataset
    trainer.prepare_policy_evaluation = prepare
    trainer.main()
