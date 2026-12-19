"""Audit retained checkpoints on all100 references without changing training selection."""
import argparse,json
from pathlib import Path
import torch
from lerobot.scripts import lerobot_train
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import LeRobotDatasetMetadata
from lerobot.policies import make_policy,make_pre_post_processors
from lerobot.envs import make_env,close_envs,make_env_pre_post_processors
from lerobot.utils.random_utils import set_seed
from paper_eval import PaperRuntime


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',type=int,default=100);a=p.parse_args()
    cfg=TrainPipelineConfig.from_pretrained(a.checkpoint/'train_config.json')
    cfg.policy.pretrained_path=a.checkpoint;cfg.policy.device='cuda';cfg.eval.n_episodes=a.episodes
    if cfg.seed is not None:
        set_seed(cfg.seed)
    torch.backends.cudnn.deterministic = cfg.cudnn_deterministic
    torch.backends.cudnn.benchmark = not cfg.cudnn_deterministic
    torch.backends.cuda.matmul.allow_tf32 = True
    eval_seed = cfg.eval.start_seed if cfg.eval.start_seed is not None else cfg.seed
    meta=LeRobotDatasetMetadata(cfg.dataset.repo_id,root=cfg.dataset.root)
    policy=make_policy(cfg.policy,ds_meta=meta).eval()
    pre,post=make_pre_post_processors(policy_cfg=cfg.policy,dataset_stats=meta.stats)
    envpre,envpost=make_env_pre_post_processors(env_cfg=cfg.env,policy_cfg=cfg.policy)
    runtime=PaperRuntime(cfg)
    envs=make_env(cfg.env,n_envs=1,use_async_envs=False)
    try:
        with torch.no_grad():
            result=runtime(envs=envs,policy=policy,env_preprocessor=envpre,env_postprocessor=envpost,preprocessor=pre,postprocessor=post,n_episodes=a.episodes,start_seed=eval_seed)
    finally:close_envs(envs)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
