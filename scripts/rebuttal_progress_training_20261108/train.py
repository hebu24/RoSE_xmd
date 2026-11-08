"""One curriculum-finetuned IP per task; frozen STPM and unchanged action labels."""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/rebuttal_progress_20261108'))
from common import TASKS, task_paths
from run_eval import setup_imports, strictly_ordered

SIGMAS=[0.,.02,.05,.10,.20]

def warp_reference(values, mask, sigma, rng):
    values=values.clone();mask=mask.clone()
    if sigma==0:
        return values,mask
    visible=torch.nonzero(mask[:,:7].any(dim=1)).flatten().numpy()
    if not len(visible):return values,mask
    old=values[visible,-1].numpy().astype(float)
    new=strictly_ordered(old+rng.normal(0,sigma,len(old)))
    support_x=old.copy();support_y=new.copy()
    if old[0]>0:
        support_x=np.r_[0,support_x];support_y=np.r_[0,support_y]
    if old[-1]<1:
        support_x=np.r_[support_x,1];support_y=np.r_[support_y,1]
    timeline=np.interp(values[:,-1].numpy(),support_x,support_y)
    values[:,-1]=torch.as_tensor(timeline,dtype=values.dtype)
    mask[:,-1]=values[:,-1]
    assert np.all(np.diff(new)>0)
    return values,mask

class CurriculumDataset(Dataset):
    def __init__(self,base,args):
        self.base=base;self.args=args
    def __len__(self):return len(self.base)
    def __getitem__(self,item):
        index,stage=item
        sigma=SIGMAS[stage]
        sample=self.base[index]
        if sigma:
            from utils.stpm_utils import build_dual_mas_window_condition_batch
            trajectory,start,_=self.base.slices[index]
            original=self.base.trajectories['mas'][trajectory]
            original_mask=self.base.trajectories['mask'][trajectory]
            length=len(self.base.trajectories['actions'][trajectory])
            values,mask=warp_reference(original,original_mask,sigma,np.random)
            step=start+self.args.obs_horizon-1
            progress=original[step,-1].reshape(1,1)
            common=dict(traj_lengths=[length],traj_ids=torch.tensor([0]),current_progress=progress,
                        obs_horizon=self.args.obs_horizon,long_window_horizon=self.args.long_window_horizon,
                        short_window_horizon=self.args.short_window_horizon,
                        long_window_backward_length=self.args.long_window_backward_length,
                        long_window_forward_length=self.args.long_window_forward_length,
                        device=torch.device('cpu'),dtype=torch.float32)
            # Recompute nearest-progress anchors as at inference; changing only the
            # progress column in an index-selected training window would be wrong.
            window=build_dual_mas_window_condition_batch(mas_list=[values],**common)
            visibility=build_dual_mas_window_condition_batch(mas_list=[mask],**common)
            for key in ['mas_long_window','mas_short_window']:
                sample['observations'][key]=window[key][0]
                sample['observations'][key+'_mask']=visibility[key][0]
        sample['augmentation_stage']=stage
        return sample

class CurriculumBatches(Sampler):
    def __init__(self,length,batch,steps,seed):
        self.length=length;self.batch=batch;self.steps=steps;self.seed=seed
    def __len__(self):return self.steps
    def __iter__(self):
        rng=np.random.default_rng(self.seed)
        order=rng.permutation(self.length);cursor=0
        for step in range(self.steps):
            if cursor+self.batch>self.length:
                order=rng.permutation(self.length);cursor=0
            indices=order[cursor:cursor+self.batch];cursor+=self.batch
            stage=min(4,step//(self.steps//5))
            yield [(int(i),stage) for i in indices]

def init_worker(worker):
    seed=torch.initial_seed()%2**32
    random.seed(seed);np.random.seed(seed);torch.set_num_threads(1)

def atomic_save(value,path):
    temporary=path.with_suffix('.tmp')
    torch.save(value,temporary);temporary.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--smoke-sources',type=int,default=0)
    a=p.parse_args()
    assert a.steps%5==0
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(2)
    random.seed(1);np.random.seed(1);torch.manual_seed(1)
    torch.backends.cudnn.deterministic=True
    mam=setup_imports()
    import gymnasium as gym
    from utils.make_env import make_eval_envs
    from utils.utils import build_state_obs_extractor,convert_obs
    from utils.denormalize_utils import load_action_denorm_stats
    from diffusers.training_utils import EMAModel
    from h5py import File
    work,protocol,initial=task_paths(a.task)
    args=mam.Args(**json.loads(protocol.read_text())['args'])
    args.long_window_horizon=args.long_window_backward_length+args.long_window_forward_length
    args.num_demos=500;args.capture_video=False
    mam.args=args
    device=torch.device('cuda');mam.device=device
    env_kwargs=dict(control_mode=args.control_mode,reward_mode='sparse',obs_mode='rgb',render_mode='rgb_array',
                    max_episode_steps=args.max_episode_steps,human_render_camera_configs=dict(shader_pack='default'))
    raw=gym.make(a.task,**env_kwargs)
    rawspace=raw.observation_space
    raw.close()
    envs=make_eval_envs(a.task,1,'physx_cpu',env_kwargs,dict(obs_horizon=args.obs_horizon),wrappers=[mam.FlattenRGBDObservationWrapper])
    extractor=build_state_obs_extractor(a.task)
    process=partial(convert_obs,concat_fn=partial(np.concatenate,axis=-1),
                    transpose_fn=partial(np.transpose,axes=(0,3,1,2)),state_obs_extractor=extractor,depth=False)
    selected=None
    with File(work/'data/train.h5','r') as f:
        keys=sorted([k for k in f if k.startswith('traj_')],key=lambda x:int(x.split('_')[-1]))
        sources=[int(f[k]['source_episode_id'][()]) for k in keys]
        assert len(set(sources))==500 and len(keys)==2000
        if a.smoke_sources:
            allowed=set(sorted(set(sources))[:a.smoke_sources])
            selected=[i for i,s in enumerate(sources) if s in allowed]
    base=mam.SmallDemoDataset_MasWindowDiffusionPolicy(str(work/'data/train.h5'),process,rawspace,
          torch.device('cpu'),None,traj_indices=selected,state_obs_extractor=extractor)
    dataset=CurriculumDataset(base,args)
    # Check actual train samples: clean identity and invariant supervised targets.
    checks=[]
    for index in np.linspace(0,len(base)-1,5,dtype=int):
        plain=base[int(index)];clean=dataset[(int(index),0)];noisy=dataset[(int(index),4)]
        for key in plain['observations']:assert torch.equal(plain['observations'][key],clean['observations'][key]),key
        for key in ['actions','action_mask']:
            assert torch.equal(plain[key],noisy[key]),key
        for key in ['rgb','state','state_is_normalized']:
            assert torch.equal(plain['observations'][key],noisy['observations'][key]),key
        checks.append(dict(index=int(index),window_changed=not torch.equal(plain['observations']['mas_long_window'],noisy['observations']['mas_long_window'])))
    assert any(x['window_changed'] for x in checks)
    (a.output/'augmentation_validation.json').write_text(json.dumps(checks,indent=2))
    ck=torch.load(initial,map_location='cpu',weights_only=False,mmap=True)
    agent=mam.Agent(envs,args).to(device)
    agent.load_state_dict(ck['ema_agent'],strict=True)
    base_iteration=int(ck['iteration'])
    lo,hi=load_action_denorm_stats(str(work/'data/train.h5'))
    agent.set_action_denormalizer(lo,hi,device)
    del ck
    ema=EMAModel(parameters=agent.parameters(),power=.75)
    optimizer=torch.optim.AdamW(agent.parameters(),lr=a.lr,betas=(.95,.999),weight_decay=1e-6)
    warmup=min(200,max(1,a.steps//10))
    def schedule(step):
        if step<warmup:return (step+1)/warmup
        fraction=(step-warmup)/max(1,a.steps-warmup)
        return .1+.9*.5*(1+math.cos(math.pi*fraction))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    sampler=CurriculumBatches(len(dataset),a.batch,a.steps,1)
    loader=DataLoader(dataset,batch_sampler=sampler,num_workers=a.workers,pin_memory=True,
                      persistent_workers=a.workers>0,worker_init_fn=init_worker)
    config=dict(task=a.task,initial_checkpoint=str(initial),initial_iteration=base_iteration,initial_weights='ema_agent',
                finetune_steps=a.steps,batch_size=a.batch,learning_rate=a.lr,workers=a.workers,
                curriculum=[dict(start=i*a.steps//5+1,end=(i+1)*a.steps//5,sigma=s) for i,s in enumerate(SIGMAS)],
                train_sources=500 if not a.smoke_sources else a.smoke_sources,mask_distribution='Original four families, 25% each',
                labels_unchanged=True,stpm_frozen=True,checkpoint_selection='Final step only; no evaluation-based selection',
                reference_augmentation='Same Gaussian timestamps + sorting + tie separation + interpolated timeline as prior inference test; reselect windows at unperturbed current progress',
                training_seed=1,smoke=bool(a.smoke_sources))
    (a.output/'config.json').write_text(json.dumps(config,indent=2))
    start=time.monotonic();block=start;losses=[];stage_counts=Counter()
    agent.train()
    def save(step,filename):
        raw_state={k:v.detach().cpu().clone() for k,v in agent.state_dict().items()}
        ema.store(agent.parameters());ema.copy_to(agent.parameters())
        ema_state={k:v.detach().cpu().clone() for k,v in agent.state_dict().items()}
        ema.restore(agent.parameters())
        record=dict(iteration=base_iteration+step,finetune_step=step,agent=raw_state,ema_agent=ema_state,
                    optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),ema=ema.state_dict(),
                    config=config,rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),
                    rng_numpy=np.random.get_state(),rng_python=random.getstate())
        atomic_save(record,a.output/filename)
    with (a.output/'train.jsonl').open('x',buffering=1) as stream:
        for step,batch in enumerate(loader,1):
            expected=min(4,(step-1)//(a.steps//5))
            assert (batch['augmentation_stage']==expected).all()
            stage_counts[expected]+=len(batch['augmentation_stage'])
            batch=mam.move_batch_to_device(batch,device)
            optimizer.zero_grad(set_to_none=True)
            loss=agent.compute_loss(batch['observations'],batch['actions'],batch['action_mask'])
            if not torch.isfinite(loss):raise ValueError(f'Nonfinite loss step {step}')
            loss.backward();optimizer.step();scheduler.step();ema.step(agent.parameters())
            losses.append(float(loss.detach()))
            if step%100==0 or step==a.steps:
                now=time.monotonic()
                info=dict(step=step,total=a.steps,stage=expected,sigma=SIGMAS[expected],loss=float(np.mean(losses)),
                          updates_per_second=len(losses)/(now-block),elapsed_seconds=now-start,
                          lr=optimizer.param_groups[0]['lr'],gpu_peak_gb=torch.cuda.max_memory_allocated()/2**30)
                stream.write(json.dumps(info)+'\n');(a.output/'status.json').write_text(json.dumps(dict(state='TRAINING',**info)))
                print(json.dumps(info),flush=True);losses=[];block=now
            if step%(a.steps//5)==0:save(step,'latest.pt')
    save(a.steps,'final.pt')
    completion=dict(state='COMPLETE',steps=a.steps,elapsed_seconds=time.monotonic()-start,
                    stage_sample_counts=dict(stage_counts),checkpoint=str(a.output/'final.pt'))
    (a.output/'status.json').write_text(json.dumps(completion,indent=2))
    print(json.dumps(completion),flush=True)
    envs.close()

if __name__=='__main__':main()
