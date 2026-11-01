"""Prepare exactly 500 source training demos; preserve original mask semantics."""
import argparse,json,sys,hashlib
from pathlib import Path
import h5py,numpy as np
from omegaconf import OmegaConf
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'dependencies'))
from data_preprocess import data_preprocess_mixed as m
from align_state import align
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--task',required=True,choices=['LiftPegUpright-v1','PokeCube-v1']);p.add_argument('--maniskill',type=Path,required=True);a=p.parse_args()
a.source=a.source.resolve();a.output=a.output.resolve()
a.output.mkdir(parents=True,exist_ok=False)
with h5py.File(a.source) as f:
 keys=sorted([k for k in f if k.startswith('traj_')],key=lambda k:int(k[5:]))
 assert len(keys)>=600, len(keys)
 for k in keys[:600]:
  assert f[k]['success'][:].any(),k
  assert np.isfinite(f[k]['actions'][:]).all(),k
# Use the documented preprocessing's 5:1 split, seed defaults 0, normalization and masks.
sys.argv=['prepare','--input-h5',str(a.source),'--output-dir',str(a.output),'--output-prefix',a.task+'_mam500',
 '--env-id',a.task,'--action-dim','7','--num-traj','600','--mask-assign-mode','one_demo_multi_mask',
 '--train-num-mask-type','4','--train-mask-type-list','["points","3D_points","3D_points","pose_motion_planning"]',
 '--train-mask-ratio-list','[1,1,0.2,0.2]','--train-mask-composition-list','[0.25,0.25,0.25,0.25]',
 '--eval-num-mask-type','5','--eval-mask-type-list','["points","3D_points","3D_points","pose_motion_planning","mix0"]',
 '--eval-mask-ratio-list','[1,1,0.2,0.2,1]','--eval-mask-composition-list','[0.2,0.2,0.2,0.2,0.2]']
m.main()
ids={};seeds={}
rawmeta=json.loads(a.source.with_suffix('.json').read_text());byid={int(x['episode_id']):x for x in rawmeta['episodes']}
for split,ncopy,nsource in [('train',4,500),('eval',5,100)]:
 h=list(a.output.glob(f'*_{split}.h5'));assert len(h)==1
 align(h[0])
 for suffix in ['.h5','.json']:(a.output/f'{split}{suffix}').symlink_to(h[0].with_suffix(suffix).name)
 with h5py.File(h[0]) as f:
  groups=[f[k] for k in f if k.startswith('traj_')]
  source_ids=[int(g['source_episode_id'][()]) for g in groups]
  unique,counts=np.unique(source_ids,return_counts=True)
  assert len(unique)==nsource and np.all(counts==ncopy),(split,len(unique),counts)
  ids[split]=list(map(int,unique));seeds[split]=[byid[i]['episode_seed'] for i in ids[split]]
assert set(ids['train']).isdisjoint(ids['eval'])
assert set(seeds['train']).isdisjoint(seeds['eval'])
# STPM uses one unmasked raw copy per policy-training source only, avoiding duplicate-mask train/val leakage.
with h5py.File(a.source) as src,h5py.File(a.output/'stpm_train.h5','x') as dst:
 for j,i in enumerate(ids['train']):src.copy(f'traj_{i}',dst,name=f'traj_{j}')
cfg=OmegaConf.load(HERE/'stpm_template.yaml')
stpm=a.output.parent/'stpm'
cfg.general.repo_id=str(a.output/'stpm_train.h5');cfg.general.output_dir=str(stpm)
cfg.general.state_norm_path=str(stpm/'state_norm.json')
with h5py.File(a.output/'train.h5') as f:
 cfg.general.state_paths=[x.decode() if isinstance(x,bytes) else str(x) for x in f['meta/state_paths'][()]]
cfg.general.task_name=a.task
cfg.general.task_description='lift the peg upright' if a.task=='LiftPegUpright-v1' else 'use the peg to poke the cube to its goal'
cfg.encoders.vision_ckpt=str(a.maniskill.resolve()/'pretrained/clip-vit-base-patch32')
cfg.general.project_name=a.task+'_mam500_md20261028';cfg.model.resume_training=False
cfg.train.num_epochs=100000;cfg.optim.total_steps=100000
OmegaConf.save(cfg,a.output.parent/'stpm_config.yaml')
# Full-budget scheduler retained for smoke: max_steps stops after 2 updates.
smoke=OmegaConf.create(OmegaConf.to_container(cfg))
with h5py.File(a.output/'stpm_train.h5') as src,h5py.File(a.output/'stpm_smoke_train.h5','x') as dst:
 for i in range(4): src.copy(f'traj_{i}',dst)
smoke.general.repo_id=str(a.output/'stpm_smoke_train.h5')
smoke.general.output_dir=str(a.output.parent/'stpm_smoke')
smoke.general.state_norm_path=str(a.output.parent/'stpm_smoke/state_norm.json')
smoke.train.max_steps=2;smoke.train.num_epochs=1;smoke.train.eval_every=1
OmegaConf.save(smoke,a.output.parent/'stpm_smoke_config.yaml')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
manifest={'source':str(a.source),'source_sha256':sha(a.source),'source_ids':ids,'source_seeds':seeds,
 'task':a.task,'split_note':'stock MAM split: first600 replay sources, seed0; differs from DP split drawn from640','num_train_sources':500,'num_eval_sources_available':100,'eval_selected_sources':20,'eval_slots':5,
 'normalization':'stock preprocessing: fitted on all first600 source demos, before split (includes eval); not train-only',
 'stpm':'new training using policy train sources only; local prior STPM hyperparameters, not verified historical paper STPM',
 'state_order':'sorted leaf order; normalized state and min/max jointly permuted',
 'hashes':{n:sha(a.output/n) for n in ['train.h5','eval.h5','stpm_train.h5']}}
(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('VALIDATED train 500x4=2000, eval available100x5; policy evaluates20x5=100',flush=True)
