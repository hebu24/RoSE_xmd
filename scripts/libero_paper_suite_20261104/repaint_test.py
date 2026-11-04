"""Exercise short0 preprocessing, absolute-relative normalization and final overwrite."""
import json
from pathlib import Path
import torch
from lerobot.scripts import lerobot_train
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import LeRobotDatasetMetadata
from lerobot.policies.mam.processor_mam import make_mam_pre_post_processors,MAM_SHORT_WINDOW,MAM_SHORT_WINDOW_MASK
from lerobot.policies.mam.modeling_mam import MamDiffusionModel
from lerobot.policies.mam.eval_mam import load_mam_eval_episodes,_build_mam_fields
from types import SimpleNamespace
from diffusers import DDPMScheduler

ROOT=Path(__file__).resolve().parents[2]
cfg=TrainPipelineConfig.from_pretrained(Path(__file__).parent/'configs/ip_refmix.json').policy
cfg.device='cpu';cfg.inpainting=True
meta=LeRobotDatasetMetadata('local/libero10_500_refmix_train',root=ROOT/'data/libero_paper_20261104/refmix_train')
pre,post=make_mam_pre_post_processors(cfg,meta.stats)
episodes=load_mam_eval_episodes('local/libero10_100first50_refmix_eval',ROOT/'data/libero_paper_20261104/refmix_eval',episodes=[0])
state=torch.zeros(1,14);state[:,6]=1
batch={'observation.state':state,'observation.images.image':torch.zeros(1,3,128,128),'observation.images.image2':torch.zeros(1,3,128,128)}
batch.update(_build_mam_fields(episodes,torch.zeros(1),cfg,0,1))
processed=pre(batch)
known,mask=MamDiffusionModel._build_inpainting_inputs(SimpleNamespace(config=cfg),processed)
assert cfg.mas_short_window_horizon==0 and int(mask.sum())==31*2
class Zero(torch.nn.Module):
 def forward(self,sample,timestep,global_cond):return torch.zeros_like(sample)
model=SimpleNamespace(config=cfg,noise_scheduler=DDPMScheduler(num_train_timesteps=100),num_inference_steps=4,unet=Zero())
out=MamDiffusionModel.conditional_sample(model,1,torch.zeros(1,1),action_known_0=known,action_mask=mask)
assert torch.equal(out[mask>.5],known[mask>.5])
record={'config_short_horizon':0,'effective_short_shape':list(processed[MAM_SHORT_WINDOW].shape),'visible_entries':int(mask.sum()),'final_overwrite_exact':True}
(ROOT/'artifacts/libero_deployment_20261104/repaint_test.json').write_text(json.dumps(record,indent=2));print(record)
