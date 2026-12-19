"""Read resumed policy tensors locally while keeping the persistent checkpoint identity for rotation."""
from pathlib import Path
import runpy
import sys

from lerobot.configs.train import TrainPipelineConfig
from lerobot.scripts import lerobot_train_recovery as training
from lerobot.utils import random_utils


def configure_resume(shared, staged):
    validate = TrainPipelineConfig.validate
    load_state = training.load_training_state
    load_rng = random_utils.load_rng_state

    def validate_resume(config):
        validate(config)
        assert config.resume and config.checkpoint_path == staged
        # validate() already pointed the policy and processors at the staged weights.
        # Native best/last comparisons must use the persistent directory until a new save commits.
        config.checkpoint_path = shared

    def load_local_state(directory, optimizer, scheduler):
        assert directory == shared
        return load_state(staged, optimizer, scheduler)

    def load_local_rng(directory):
        if directory == shared / 'training_state':
            directory = staged / 'training_state'
        return load_rng(directory)

    TrainPipelineConfig.validate = validate_resume
    training.load_training_state = load_local_state
    random_utils.load_rng_state = load_local_rng


if __name__ == '__main__':
    shared, staged, entry = map(Path, sys.argv[1:4])
    assert shared.is_dir() and shared != staged and staged.name == shared.name
    configure_resume(shared, staged)
    sys.argv = [str(entry), *sys.argv[4:]]
    sys.path.insert(0, str(entry.parent))
    runpy.run_path(str(entry), run_name='__main__')
