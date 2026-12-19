"""Train with audited fixed-reference evaluations, preserving native checkpoints."""
from lerobot.scripts import lerobot_train_recovery as lerobot_train
from lerobot.utils.import_utils import register_third_party_plugins
from paper_eval import prepare

if __name__=='__main__':
    register_third_party_plugins()
    lerobot_train.prepare_policy_evaluation=prepare
    lerobot_train.main()
