import argparse
import copy
import hashlib
import json
import math
import random
import signal
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import DemoDataset
from model import ColosseumIP
from geometry import POLICY_ENCODING


def save_atomic(value,path):
    tmp = path.with_suffix('.tmp'); torch.save(value,tmp); tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=50000);p.add_argument('--random-steps',type=int,default=25000)
    p.add_argument('--microbatch',type=int,default=64);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--save-every',type=int,default=2500)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--min-demos',type=int,default=100)
    a=p.parse_args(); assert a.batch%a.microbatch==0
    a.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    try:
        dataset=DemoDataset(a.data,a.batch,a.random_steps,stride=a.stride)
    except ValueError as error:
        if not str(error).startswith('Rotation discontinuity'):raise
        from continuous_data import ContinuousDemoDataset
        dataset=ContinuousDemoDataset(a.data,a.batch,a.random_steps,stride=a.stride)
    continuous_rotation=getattr(dataset,'continuous_rotation',False)
    if len(dataset.paths)<a.min_demos:raise ValueError(f'Only {len(dataset.paths)}/{a.min_demos} demos; training gate not satisfied')
    if a.min_demos>=100 and dataset.renderers!={'nvidia'}:
        raise ValueError(f'Formal training requires uniform NVIDIA rendering: {dataset.renderers}')
    model=ColosseumIP().cuda()
    for name,value in [('action_low',dataset.low),('action_high',dataset.high),('state_low',dataset.state_low),('state_high',dataset.state_high)]:
        getattr(model,name).copy_(torch.from_numpy(value).cuda())
    ema=copy.deepcopy(model).eval();optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,betas=(.95,.999),weight_decay=1e-6)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(demos=len(dataset.paths),renderers=sorted(dataset.renderers),frames=sum(len(x[0]) for x in dataset.episodes),parameters=sum(p.numel() for p in model.parameters()),
                  observation='front+wrist RGB128, proprio14',action=POLICY_ENCODING+('_continuous' if continuous_rotation else ''),progress='ordered local geometric cursor',
                  train_manifest=[dict(file=x.name,size=x.stat().st_size) for x in dataset.paths])
    source_dir=Path(__file__).resolve().parent
    config['code_sha256']={name:hashlib.sha256((source_dir/name).read_bytes()).hexdigest() for name in ('data.py','geometry.py','model.py')}
    if continuous_rotation:
        for name in ('continuous_data.py','rotation_continuity.py'):
            config['code_sha256'][name]=hashlib.sha256((source_dir/name).read_bytes()).hexdigest()
        (a.output/'rotation_audit.json').write_text(json.dumps(dataset.rotation_audit,indent=2))
    resume=a.output/'latest.pt';start=0
    if resume.exists():
        ck=torch.load(resume,map_location='cuda',weights_only=False)
        for key in ('steps','random_steps','batch','seed','stride','action','train_manifest','code_sha256'):
            if ck['config'][key]!=config[key]: raise ValueError(f'Resume configuration changed: {key}')
        model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);optimizer.load_state_dict(ck['optimizer']);start=ck['step']
        torch.set_rng_state(ck['rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu());del ck
        if start>=a.steps:
            print(json.dumps(dict(status='already_complete',step=start,checkpoint=str(resume))),flush=True)
            return
    (a.output/'config.json').write_text(json.dumps(config,indent=2))
    if start==0:
        archived=a.output/'source';archived.mkdir(exist_ok=True)
        for name in tuple(config['code_sha256'])+('train.py','sources.json'):
            shutil.copy2(source_dir/name,archived/name)
    stop=False
    def request_stop(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    loader=DataLoader(dataset,sampler=range(start*a.batch,a.steps*a.batch),batch_size=a.microbatch,
                      num_workers=a.workers,pin_memory=True,persistent_workers=a.workers>0)
    iterator=iter(loader);tic=time.time();step=start
    for step in range(start+1,a.steps+1):
        warmup=min(1.,step/500);frac=(step-1)/a.steps
        lr=a.lr*warmup*(.1+.9*(1+math.cos(math.pi*frac))/2)
        for g in optimizer.param_groups:g['lr']=lr
        optimizer.zero_grad(set_to_none=True);loss_sum=0.
        for _ in range(a.batch//a.microbatch):
            batch={k:v.cuda(non_blocking=True) for k,v in next(iterator).items()}
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=model.loss(**batch)
            if not torch.isfinite(loss):raise FloatingPointError(f'Non-finite loss at {step}')
            (loss/(a.batch//a.microbatch)).backward();loss_sum+=loss.item()/(a.batch//a.microbatch)
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
        decay=min(.9999,1-(step+1)**(-.75))
        with torch.no_grad():
            for dest,src in zip(ema.parameters(),model.parameters()):dest.lerp_(src,1-decay)
        if step%100==0 or step==start+1:
            record=dict(step=step,stage='random' if step<=a.random_steps else 'mask_specific',loss=loss_sum,grad=float(grad),lr=lr,
                        elapsed=time.time()-tic,steps_per_second=(step-start)/(time.time()-tic),time=time.time(),gpu_peak_gb=torch.cuda.max_memory_allocated()/1e9)
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
        if step%a.save_every==0 or step in (a.random_steps,a.steps) or stop:
            ck=dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),step=step,config=config,
                    rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
            save_atomic(ck,resume)
            if step in (a.random_steps,a.steps):
                save_atomic(dict(ema=ema.state_dict(),step=step,config=config),a.output/f'{"random" if step==a.random_steps else "specific"}.pt')
            print(json.dumps(dict(checkpoint=str(resume),step=step)),flush=True)
        if stop:break
    if step==a.steps:(a.output/'TRAINING_DONE.json').write_text(json.dumps(dict(step=step,elapsed=time.time()-tic)))


if __name__=='__main__':main()
