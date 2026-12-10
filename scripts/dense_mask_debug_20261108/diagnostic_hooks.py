import json
import torch
from evaluate import evaluate_mam as module

def install(agent,mode,out):
    predict=module.predict_current_progress_from_histories
    window=module.build_dual_mas_window_condition_batch
    get_action=agent.get_action
    context={}
    stream=(out/'trace.jsonl').open('w',buffering=1)
    def traced_predict(**kw):
        result=predict(**kw)
        context['steps']=kw['step_ptr'].detach().cpu().tolist()
        context['predicted_progress']=result.detach().cpu().flatten().tolist()
        return result
    def traced_window(**kw):
        lengths=[int(kw['traj_lengths'][int(i)]) for i in kw['traj_ids']]
        p=kw['current_progress']
        if mode=='time':
            p=torch.tensor([min(1.0,t/max(n-1,1)) for t,n in zip(context['steps'],lengths)],device=p.device,dtype=p.dtype)[:,None]
            kw['current_progress']=p
        context['used_progress']=p.detach().cpu().flatten().tolist()
        context['lengths']=lengths
        context['mas_indices']=[int(torch.argmin(torch.abs(kw['mas_list'][int(i)][:,-1].to(p.device)-p[j,0])).item()) for j,i in enumerate(kw['traj_ids'])]
        return window(**kw)
    def traced_action(obs):
        context['raw_state']=obs['state'][0,-1].detach().cpu().tolist()
        context['normalized_state']=agent.maybe_normalize_state(obs)[0,-1].detach().cpu().tolist()
        action=get_action(obs)
        context['first_action']=action[0,0].detach().cpu().tolist()
        stream.write(json.dumps(context)+'\n')
        return action
    module.predict_current_progress_from_histories=traced_predict
    module.build_dual_mas_window_condition_batch=traced_window
    agent.get_action=traced_action
