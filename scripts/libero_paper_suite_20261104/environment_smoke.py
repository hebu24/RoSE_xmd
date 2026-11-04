"""Two-step real LIBERO rollout with full-size STC; no success-rate claim."""
import argparse,json,os
from pathlib import Path
import torch
from lerobot.scripts import lerobot_train
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import LeRobotDatasetMetadata
from lerobot.envs import make_env,close_envs,make_env_pre_post_processors
from lerobot.policies import make_policy,make_pre_post_processors
from paper_eval import PaperRuntime

ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser();parser.add_argument('--model',default='stc',choices=['stc','dp','dit','ip_refmix']);args=parser.parse_args()
cfg=TrainPipelineConfig.from_pretrained(Path(__file__).parent/'configs'/f'{args.model}.json')
cfg.output_dir=ROOT/'outputs/libero_deployment_smoke_20261104'/f'env_{args.model}'
cfg.env.task_ids=[0];cfg.env.episode_length=2;cfg.eval.n_episodes=1
meta=LeRobotDatasetMetadata(cfg.dataset.repo_id,root=cfg.dataset.root)
policy=make_policy(cfg.policy,ds_meta=meta).eval()
pre,post=make_pre_post_processors(policy_cfg=cfg.policy,dataset_stats=meta.stats)
ep,eo=make_env_pre_post_processors(env_cfg=cfg.env,policy_cfg=cfg.policy)
runtime=PaperRuntime(cfg)
if args.model!='stc':runtime.proxy.stpm_paths={'libero_10/0':str(ROOT/'outputs/libero_deployment_smoke_20261104/stpm_task0')}
envs=make_env(cfg.env,n_envs=1,use_async_envs=False)
try:
 with torch.inference_mode():
  result=runtime(envs=envs,policy=policy,preprocessor=pre,postprocessor=post,env_preprocessor=ep,env_postprocessor=eo,n_episodes=1,start_seed=100000)
finally:close_envs(envs)
assert len(result['per_episode'])==1 and result['per_episode'][0]['n_constraints']>0
result['smoke_only']=True
if args.model in ['dp','dit']:assert result['paired_repaint']['protocol']['known_entries']>0
(ROOT/f'artifacts/libero_deployment_20261104/environment_smoke_{args.model}.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result['overall']))
