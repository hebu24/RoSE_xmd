"""Meaningful numerical and real-data/runtime checks, never a paper result."""
import argparse, copy, json, os
from pathlib import Path
import torch
from accelerate import Accelerator
from types import SimpleNamespace
from lerobot.scripts.lerobot_train import update_policy
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import make_dataset
from lerobot.datasets.training import prepare_dataset_for_training
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn
from paper_eval import control_error

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def numerical():
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.fc=torch.nn.Linear(3,2)
        def forward(self,b):return ((self.fc(b['x'])-b['action'])**2).mean(),None
    torch.manual_seed(1);a=Model();b=copy.deepcopy(a)
    batch={'x':torch.randn(11,3),'action':torch.randn(11,2)}
    for model,micro in [(a,11),(b,4)]:
        opt=torch.optim.SGD(model.parameters(),lr=.1)
        sched=torch.optim.lr_scheduler.StepLR(opt,1,.5)
        os.environ['ROSE_MICROBATCH']=str(micro)
        update_policy(SimpleNamespace(),model,batch,opt,10,Accelerator(cpu=True),sched)
        assert sched.last_epoch==1 and opt.param_groups[0]['lr']==.05
    assert max(float((x-y).abs().max().detach()) for x,y in zip(a.parameters(),b.parameters()))<1e-7
    e=control_error(torch.tensor([[0.,0.],[1.,1.]]),torch.tensor([[0.,1.]]),torch.ones(1,2),{'min':[0,0],'max':[1,1]})
    assert abs(e['ce_l2']-2)<1e-6 and abs(e['ce_legacy']-1)<1e-6
    print('Numerical gradient accumulation and CE checks passed',flush=True)

def model_check(name):
    cfg=TrainPipelineConfig.from_pretrained(HERE/'configs'/f'{name}.json')
    cfg.eval_freq=0;cfg.num_workers=0;cfg.batch_size=2
    cfg.dataset.episodes=[0,1]
    dataset=make_dataset(cfg)
    prepare_dataset_for_training(cfg,dataset,configure_eval=False)
    policy=make_policy(cfg.policy,ds_meta=dataset.meta)
    pre,post=make_pre_post_processors(policy_cfg=cfg.policy,dataset_stats=dataset.meta.stats)
    batch=lerobot_collate_fn([dataset[0],dataset[1]])
    batch=pre(batch)
    opt=torch.optim.Adam(policy.parameters(),lr=1e-4)
    os.environ['ROSE_MICROBATCH']='1'
    metrics,_=update_policy(SimpleNamespace(),policy,batch,opt,10,Accelerator())
    assert torch.isfinite(torch.tensor(metrics.loss))
    if name in ['ip_random','ip_refmix']:
        from lerobot.policies.mam.processor_mam import make_mam_pre_post_processors
        cfg.policy.inpainting=True
        pre,_=make_mam_pre_post_processors(cfg.policy,dataset.meta.stats)
        prepared=pre(lerobot_collate_fn([dataset[0],dataset[1]]))
        prepared['observation.images']=torch.stack([prepared[k] for k in cfg.policy.image_features],dim=-4)
        policy.eval()
        with torch.inference_mode():
            actions=policy.diffusion.generate_actions(prepared)
            known,mask=policy.diffusion._build_inpainting_inputs(prepared)
            start=cfg.policy.n_obs_steps-1;known=known[:,start:start+cfg.policy.n_action_steps];mask=mask[:,start:start+cfg.policy.n_action_steps]>.5
            assert mask.any() and torch.equal(actions[mask],known[mask])
    result={'model':name,'loss':metrics.loss,'parameters':sum(p.numel() for p in policy.parameters()),'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'batch':2,'microbatch':1}
    print(json.dumps(result),flush=True)
    out=ROOT/'artifacts/libero_deployment_20261104';out.mkdir(exist_ok=True)
    (out/f'smoke_{name}.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['dp','dit','stc','ip_random','ip_refmix']);a=p.parse_args()
    numerical()
    if a.model:model_check(a.model)
