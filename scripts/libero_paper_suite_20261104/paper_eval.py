"""Fixed-reference evaluation shared by baselines, STC and IP; paired RePaint."""
import copy
import random
from dataclasses import fields
import json
from pathlib import Path
import time
import numpy as np
import torch


def control_error(actions, reference, mask, stats):
    """Paper nearest-point L2 and historical dimension-divided variant, separately."""
    lo=torch.as_tensor(stats['min'],dtype=torch.float32);hi=torch.as_tensor(stats['max'],dtype=torch.float32)
    scale=(hi-lo).clamp_min(1e-8)
    actions=2*(actions.detach().cpu().float()-lo)/scale-1
    reference=2*(reference.detach().cpu().float()-lo)/scale-1
    visible=mask.detach().cpu()>0.5
    values=[];legacy=[]
    for row,selected in zip(reference,visible):
        count=int(selected.sum())
        if count:
            distance=torch.linalg.vector_norm(actions[:,selected]-row[selected],dim=1).min().item()
            values.append(distance);legacy.append(distance/count)
    return {'ce_l2':float(np.mean(values)) if values else None,
            'ce_legacy':float(np.mean(legacy)) if legacy else None,'n_constraints':len(values)}


class PaperRuntime:
    def __init__(self,cfg):
        from lerobot.policies.mam import eval_mam
        from lerobot.policies.mam.configuration_mam import MamConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        self.cfg=cfg
        self.baseline=not isinstance(cfg.policy,MamConfig)
        accepted={f.name for f in fields(MamConfig) if f.init}
        self.proxy=MamConfig(**{k:copy.deepcopy(v) for k,v in vars(cfg.policy).items() if k in accepted})
        root=Path(__file__).resolve().parents[2]
        data=root/'data/libero_paper_20261104'
        self.proxy.mam_eval_dataset_repo_id='local/libero10_100first50_refmix_eval'
        self.proxy.mam_eval_dataset_root=str(data/'refmix_eval')
        self.proxy.mam_eval_episodes=list(range(cfg.eval.n_episodes))
        self.proxy.mas_short_window_horizon=0
        self.proxy.stpm_paths={f'libero_10/{i}':str(root/f'outputs/libero_paper_suite_20261104/stpm_task{i}') for i in range(10)}
        audit=json.loads((data/'split_audit.json').read_text())
        if audit['raw_initial_state_overlap']:raise ValueError('Train/eval overlap')
        cfg.env.init_states=True
        temp=copy.copy(cfg);temp.policy=self.proxy
        self.native=eval_mam.prepare_mam_evaluation(temp)
        self.stats=LeRobotDatasetMetadata(cfg.dataset.repo_id,root=cfg.dataset.root).stats
        if cfg.dataset.use_imagenet_stats:
            from lerobot.utils.constants import IMAGENET_STATS
            for key in self.proxy.image_features:
                for kind, value in IMAGENET_STATS.items():
                    self.stats[key][kind]=torch.tensor(value,dtype=torch.float32).view(3,1,1)
        self.calls=0

    def evaluate(self,kwargs,repaint=False):
        from lerobot.policies.mam import eval_mam
        from lerobot.policies.mam.modeling_mam import MamDiffusionModel
        from lerobot.policies.mam.processor_mam import make_mam_pre_post_processors
        policy=kwargs['policy'];original_config=policy.config
        proxy=copy.deepcopy(self.proxy);proxy.inpainting=repaint
        policy.config=proxy
        model_config=policy.diffusion.config
        if not self.baseline:policy.diffusion.config=proxy
        pre,post=make_mam_pre_post_processors(proxy,self.stats)
        original_rollout=eval_mam.rollout_mam
        original_predict=policy.predict_action_chunk
        original_sample=policy.diffusion.conditional_sample
        collected={};known_holder={};traces={}
        def rollout(**kw):
            assert kw['env'].num_envs == 1
            episode_id = int(kw['episodes'][kw['episode_offset']].episode_index)
            diffusion_seed = int(kwargs['start_seed']) + episode_id
            py_state, np_state = random.getstate(), np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    random.seed(diffusion_seed)
                    np.random.seed(diffusion_seed)
                    torch.manual_seed(diffusion_seed)
                    result = original_rollout(**kw)
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)
            for i in range(kw['env'].num_envs):
                ep=kw['episodes'][kw['episode_offset']+i]
                stop=int(result['done'][i].int().argmax())+1
                traces[f'episode_{ep.episode_index}_actions']=result['action'][i,:stop].detach().cpu().numpy()
                traces[f'episode_{ep.episode_index}_reference']=ep.mas_action_absolute.cpu().numpy()
                traces[f'episode_{ep.episode_index}_mask']=ep.mas_action_mask.cpu().numpy()
                collected[ep.episode_index]=control_error(result['action'][i,:stop],ep.mas_action_absolute,ep.mas_action_mask,self.stats['mam.mas_action_absolute'])
            return result
        def predict(batch,noise=None):
            known_holder['data']=MamDiffusionModel._build_inpainting_inputs(policy.diffusion,batch)
            known,mask=known_holder['data']
            # Sparse references may legitimately have no known value in a particular window.
            known_holder['visible']=known_holder.get('visible',0)+int((mask>.5).sum())
            return original_predict(batch,noise=noise)
        def sample(batch_size,global_cond,noise=None,**kw):
            known,mask=known_holder['data']
            out=MamDiffusionModel.conditional_sample(policy.diffusion,batch_size,global_cond,noise,known,mask,**kw)
            visible=mask>.5
            if visible.any() and not torch.equal(out[visible],known.to(out)[visible]):raise AssertionError('RePaint final overwrite failed')
            return out
        try:
            eval_mam.rollout_mam=rollout
            if self.baseline and repaint:
                policy.predict_action_chunk=predict
                policy.diffusion.conditional_sample=sample
            call=dict(kwargs);call.update(preprocessor=pre,postprocessor=post)
            result=self.native(**call)
            for row in result['per_episode']:
                row.update(collected[row['mam_episode_index']])
                row['diffusion_seed'] = int(kwargs['start_seed']) + row['mam_episode_index']
            for metric in ['ce_l2','ce_legacy']:
                for success_only,label in [(False,'all'),(True,'success')]:
                    values=[r[metric] for r in result['per_episode'] if r[metric] is not None and (not success_only or r['success'])]
                    result['overall'][metric+'_'+label]=float(np.mean(values)) if values else None
            trace_dir=Path(self.cfg.output_dir)/'eval_traces';trace_dir.mkdir(parents=True,exist_ok=True)
            trace_path=trace_dir/f'{time.time_ns()}_{"repaint" if repaint else "plain"}_n{kwargs["n_episodes"]}.npz'
            np.savez_compressed(trace_path,**traces)
            result['trace_path']=str(trace_path)
            result['protocol']={'fixed_episodes':kwargs['n_episodes'],'repaint':repaint,'baseline':self.baseline,
                                'ce_normalization':'training absolute action min/max to[-1,1]','known_entries':known_holder.get('visible')}
            return result
        finally:
            eval_mam.rollout_mam=original_rollout
            policy.config=original_config;policy.diffusion.config=model_config
            policy.predict_action_chunk=original_predict;policy.diffusion.conditional_sample=original_sample
            policy.reset()

    def __call__(self,**kwargs):
        from lerobot.envs.factory import make_env
        from lerobot.envs.utils import close_envs
        # Native MAM evaluator closes each task environment. RePaint receives a new set.
        plain=self.evaluate(kwargs,False)
        if not getattr(self.cfg.policy,'use_sc',False):
            envs=make_env(self.cfg.env,n_envs=self.cfg.eval.batch_size,use_async_envs=False)
            try:
                paired=self.evaluate(dict(kwargs,envs=envs),True)
                plain['paired_repaint']=paired
            finally:close_envs(envs)
        self.calls+=1
        return plain


def prepare(cfg):
    if cfg.eval_freq<=0:return None
    return PaperRuntime(cfg)
