import json
from pathlib import Path
from types import SimpleNamespace
import gymnasium as gym
import numpy as np
import torch
from omegaconf import OmegaConf
from ordered_obs import FlattenRGBDObservationWrapper,ordered
from utils.stpm_utils import configure_stpm_rollout_state_mapping,_prepare_rollout_state_for_stpm
from mani_skill import envs
root=Path(__file__).resolve().parents[2]
cfg=OmegaConf.load(root/'outputs/ip_pick_md20261028/stpm/config.yaml')
e=FlattenRGBDObservationWrapper(gym.make('PickCube-v1',obs_mode='rgb',control_mode='pd_ee_pose',sim_backend='physx_cpu'))
rows=[]
for seed in [0,42,100]:
 obs,_=e.reset(seed=seed);raw=e.unwrapped.get_obs()
 direct=[]
 for p in cfg.general.state_paths:
  v=raw
  for key in p.split('/')[1:]:v=v[key]
  direct.append(torch.as_tensor(v).flatten())
 expected=torch.cat(direct).cpu();state=torch.as_tensor(obs['state']).flatten().cpu()
 old=SimpleNamespace(state_dim=29,state_paths=list(cfg.general.state_paths))
 configure_stpm_rollout_state_mapping(old,raw,29)
 oldmapped=_prepare_rollout_state_for_stpm(state,old)
 fixed_raw=dict(raw)
 for k in ['agent','extra']:fixed_raw[k]=ordered(fixed_raw[k])
 fixed=SimpleNamespace(state_dim=29,state_paths=list(cfg.general.state_paths))
 configure_stpm_rollout_state_mapping(fixed,fixed_raw,29)
 mapped=_prepare_rollout_state_for_stpm(state,fixed)
 row={'seed':seed,'old_max_abs_error':float((oldmapped-expected).abs().max()),'fixed_max_abs_error':float((mapped-expected).abs().max()),'old_schema':old.rollout_state_schema,'fixed_schema':fixed.rollout_state_schema}
 assert row['fixed_max_abs_error']==0 and row['old_max_abs_error']>0.1
 rows.append(row)
e.close()
(root/'outputs/ip_pick_debug_20261101/state_mapping_check.json').write_text(json.dumps(rows,indent=2))
print([(x['seed'],x['old_max_abs_error'],x['fixed_max_abs_error']) for x in rows])
