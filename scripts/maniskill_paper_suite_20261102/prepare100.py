"""One shared100/80 split and per-mask variants for main-paper Figure4."""
import argparse,json,sys,hashlib
from pathlib import Path
import h5py,numpy as np
from omegaconf import OmegaConf
from data_preprocess import data_preprocess_mixed as m
from align_state import align

p=argparse.ArgumentParser()
p.add_argument('--mam-work',type=Path,required=True)
p.add_argument('--work',type=Path,required=True)
p.add_argument('--mask-type')
p.add_argument('--ratio',type=float)
p.add_argument('--tag')
a=p.parse_args();a.work=a.work.resolve();a.mam_work=a.mam_work.resolve()
base=a.work/'fig4_data'
if not a.mask_type:
    base.mkdir(parents=True,exist_ok=False)
    old=json.loads((a.mam_work/'data/manifest.json').read_text())
    srcpath=Path(old['source']);meta=json.loads(srcpath.with_suffix('.json').read_text())
    episodes={int(x['episode_id']):x for x in meta['episodes']}
    selected={k:sorted(np.random.default_rng(0).choice(old['source_ids'][k],n,replace=False).tolist()) for k,n in [('train',100),('eval',80)]}
    assert set(selected['train']).isdisjoint(selected['eval'])
    ids=selected['train']+selected['eval']
    with h5py.File(srcpath) as src,h5py.File(base/'combined.h5','x') as combined:
        for j,i in enumerate(ids):
            assert src[f'traj_{i}/success'][()].any()
            src.copy(f'traj_{i}',combined,name=f'traj_{j}')
        for split,offset in [('train',0),('eval',100)]:
            with h5py.File(base/f'{split}.h5','x') as dest:
                for j,i in enumerate(selected[split]):src.copy(f'traj_{i}',dest,name=f'traj_{j}')
            out={k:v for k,v in meta.items() if k!='episodes'}
            out['episodes']=[dict(episodes[i],episode_id=j,source_episode_id=i) for j,i in enumerate(selected[split])]
            (base/f'{split}.json').write_text(json.dumps(out,indent=2))
    out={k:v for k,v in meta.items() if k!='episodes'}
    out['episodes']=[dict(episodes[i],episode_id=j,source_episode_id=i) for j,i in enumerate(ids)]
    (base/'combined.json').write_text(json.dumps(out,indent=2))
    seeds={k:[episodes[i]['episode_seed'] for i in v] for k,v in selected.items()}
    assert set(seeds['train']).isdisjoint(seeds['eval'])
    cfg=OmegaConf.load(a.mam_work/'stpm/config.yaml')
    cfg.general.repo_id=str(base/'train.h5');cfg.general.output_dir=str(a.work/'fig4_stpm')
    cfg.general.state_norm_path=str(a.work/'fig4_stpm/state_norm.json')
    cfg.general.project_name='Figure4_'+cfg.general.task_name
    cfg.model.resume_training=False;cfg.train.num_epochs=100000;cfg.optim.total_steps=100000
    if 'max_steps' in cfg.train:del cfg.train.max_steps
    OmegaConf.save(cfg,a.work/'fig4_stpm_config.yaml')
    (base/'manifest.json').write_text(json.dumps({'source':str(srcpath),'source_ids':selected,'seeds':seeds,
        'renumbered_ids':'train0..99 eval100..179 in combined.h5','selection_seed':0,
        'state_norm':'Mask preprocessing uses180-source stats; DiT raw state with100-train-source action stats',
        'stpm':'Trained only on these100 policy training sources; 100k optimizer budget adapted from prior local config'},indent=2))
    print('VALIDATED source-isolated train100/eval80',flush=True)
else:
    dest=a.work/'mask_data'/a.tag;dest.mkdir(parents=True,exist_ok=False)
    # Force the common split rather than stock5:1; observations and masks otherwise
    # pass through exactly the already-used preprocessing implementation.
    def fixed_split(source_episode_ids,split_seed):
        assert sorted(source_episode_ids)==list(range(180))
        return list(range(100)),list(range(100,180))
    m.split_source_episode_ids=fixed_split
    task=OmegaConf.load(a.work/'fig4_stpm_config.yaml').general.task_name
    sys.argv=['prepare','--input-h5',str(base/'combined.h5'),'--output-dir',str(dest),'--output-prefix',a.tag,
        '--env-id',task,'--action-dim','7','--num-traj','180','--mask-assign-mode','one_demo_multi_mask',
        '--train-num-mask-type','1','--train-mask-type-list',json.dumps([a.mask_type]),
        '--train-mask-ratio-list',json.dumps([a.ratio]),'--train-mask-composition-list','[1]',
        '--eval-num-mask-type','1','--eval-mask-type-list',json.dumps([a.mask_type]),
        '--eval-mask-ratio-list',json.dumps([a.ratio]),'--eval-mask-composition-list','[1]']
    m.main()
    counts={}
    for split,n in [('train',100),('eval',80)]:
        h,=dest.glob('*_'+split+'.h5');align(h)
        for suffix in ['.h5','.json']:(dest/(split+suffix)).symlink_to(h.with_suffix(suffix).name)
        with h5py.File(h) as f:
            keys=[k for k in f if k.startswith('traj_')];assert len(keys)==n
            budgets=[]
            for k in keys:
                mask=f[k+'/mask'][()][:,:7];T=len(mask)
                d={'points':2,'3D_points':3,'orientation':3,'pose_motion_planning':7}.get(a.mask_type)
                expected=int(T*a.ratio)*d if d else int(T*7*a.ratio)
                assert int(mask.sum())==expected,(k,mask.sum(),expected)
                if a.mask_type=='orientation':assert not mask[:,:3].any() and not mask[:,6:].any()
                budgets.append({'length':T,'visible_tokens':int(mask.sum())})
            counts[split]=budgets
    (dest/'manifest.json').write_text(json.dumps({'mask_type':a.mask_type,'ratio':a.ratio,'split_manifest':str(base/'manifest.json'),
        'counts':{'train':100,'eval':80},'token_budgets':counts},indent=2))
    print('VALIDATED',a.mask_type,a.ratio,'train100/eval80 mask budgets',flush=True)
