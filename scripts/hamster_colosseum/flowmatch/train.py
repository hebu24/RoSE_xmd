import argparse
import hashlib
import json
import signal
import time
from pathlib import Path
import bootstrap
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import RGBDDataset,collate
from policy import HamsterFlowActor


def atomic_save(payload,path):
    tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=500000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--microbatch',type=int,default=8);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--stride',type=int,default=4);p.add_argument('--min-demos',type=int,default=100)
    p.add_argument('--save-every',type=int,default=2500);p.add_argument('--seed',type=int,default=1)
    p.add_argument('--until-step',type=int,default=None)
    a=p.parse_args();assert a.batch%a.microbatch==0
    torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed)
    dataset=RGBDDataset(a.data,a.features,a.stride)
    if len(dataset.paths)<a.min_demos:raise RuntimeError('Insufficient demonstrations')
    if a.min_demos>=100:
        gate=json.loads((a.data/'REPLAY_GATE.json').read_text());assert gate['success']
        assert json.loads((a.data/'DATA_DONE.json').read_text())['successful_demos']>=100
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    provenance=json.loads((bootstrap.HERE/'SOURCES.json').read_text())
    for name,digest in provenance['files'].items():
        if hashlib.sha256((bootstrap.UPSTREAM/name).read_bytes()).hexdigest()!=digest:raise RuntimeError(f'Upstream source changed: {name}')
    config.update(model='official_3dfa_plus_reconstructed_hamster_fusion_v1',demos=len(dataset.paths),
                  upstream=provenance,
                  manifest=[dict(name=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in dataset.paths],
                  source_sha256={n:hashlib.sha256((bootstrap.HERE/n).read_bytes()).hexdigest() for n in ('policy.py','data.py','train.py')})
    model=HamsterFlowActor().cuda().train();model.workspace_normalizer.data.copy_(torch.from_numpy(dataset.bounds).cuda())
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-10)
    a.output.mkdir(parents=True,exist_ok=True);latest=a.output/'latest.pt';start=0
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=False)
        for k in ('steps','batch','seed','stride','manifest','source_sha256','upstream'):
            if ck['config'][k]!=config[k]:raise RuntimeError(f'Resume mismatch: {k}')
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);start=ck['step']
        torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state(ck['cuda_rng']);del ck
    (a.output/'config.json').write_text(json.dumps(config,indent=2))
    end=a.steps if a.until_step is None else min(a.steps,a.until_step)
    if start>=end:return
    stop=False
    def request_stop(*args):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    loader=iter(DataLoader(dataset,sampler=range(start*a.batch,a.steps*a.batch),batch_size=a.microbatch,
                           num_workers=a.workers,collate_fn=collate,pin_memory=True,persistent_workers=a.workers>0))
    tic=time.time()
    for step in range(start+1,end+1):
        optimizer.zero_grad(set_to_none=True);total=0.
        for _ in range(a.batch//a.microbatch):
            row=next(loader)
            features={k:v.cuda(non_blocking=True) for k,v in row.pop('features').items()}
            row={k:v.cuda(non_blocking=True) for k,v in row.items()}
            loss=model(row['action'],None,features,None,row['pcd'],row['language'],row['proprio'],
                       guidance=(row['xyz'],row['colors']))
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            (loss/(a.batch//a.microbatch)).backward();total+=loss.item()/(a.batch//a.microbatch)
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(grad):raise RuntimeError('Nonfinite gradient')
        optimizer.step()
        if step==1 or step%100==0:
            record=dict(step=step,loss=total,grad=float(grad),time=time.time(),elapsed=time.time()-tic,
                        steps_per_second=(step-start)/(time.time()-tic),peak_gb=torch.cuda.max_memory_allocated()/1e9)
            with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
        if step%a.save_every==0 or step==end or stop:
            payload=dict(step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),config=config,
                         rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
            atomic_save(payload,latest)
            if step in (50000,a.steps):atomic_save(payload,a.output/f'step_{step}.pt')
        if stop:break
    if step==a.steps:(a.output/'TRAIN_DONE.json').write_text(json.dumps(dict(step=step)))


if __name__=='__main__':main()
