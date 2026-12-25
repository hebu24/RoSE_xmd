import json,time,subprocess as sp,concurrent.futures as futures
from pathlib import Path
from safetensors import safe_open
w=Path('/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20')
jobs={'dp':('4281177','4283279',36000),'dit':('4281124','4283280',31000),'stc':('4281368','4283281',39000),'ip_random':('4281367','4283282',47000),'ip_refmix':('4281012','4283283',90000)}
def cmd(*args): return sp.check_output(args,text=True).strip()
def validate(method):
    c=(w/method/'checkpoints/last').resolve(strict=True)
    s=int(c.name); t=c/'training_state'
    assert json.loads((t/'training_step.json').read_text())['step']==json.loads((t/'scheduler_state.json').read_text())['last_epoch']==s
    for f in [t/'optimizer_state.safetensors', t/'rng_state.safetensors', c/'pretrained_model/model.safetensors']:
        with safe_open(f,framework='numpy') as v: assert v.keys()
    assert (t/'paper_sampler.pt').stat().st_size and json.loads((t/'optimizer_param_groups.json').read_text())
    freq=json.loads((w/(method+'.json')).read_text())['eval_freq']
    stages=[json.loads(l)['step'] for l in (w/method/'logs/eval_metrics.jsonl').read_text().splitlines()]
    if stages!=list(range(freq,s+1,freq)) or any(int(a.name)>s for a in c.parent.glob('[0-9]*') if a.name.isdigit()):return 0
    return s
for m,(old,new,target) in jobs.items():
    assert cmd('squeue','-h','-j',new,'-o','%T %j %N')=='RUNNING rose-paper-repaired-bw-'+m+' grogu-4-23'
    row=cmd('squeue','-h','-j',old,'-o','%T %j')
    assert row==('PENDING' if m=='ip_refmix' else 'RUNNING')+' rose-repair-'+m, row
dest=w/'blackwell-allocations.json'
tmp=dest.with_suffix('.next')
tmp.write_text(json.dumps({m:dict(parent=new,previous_step=old+'-batch') for m,(old,new,_) in jobs.items()},indent=2));tmp.replace(dest)
def migrate(m):
    old,new,target=jobs[m]
    if m=='ip_refmix':
        sp.run(['scancel',old],check=True);print(m,'retired old held job',old,flush=True);return
    while True:
        try:s=validate(m)
        except FileNotFoundError:s=0
        if s>=target:break
        if not cmd('squeue','-h','-j',old,'-o','%T').startswith('RUNNING'): raise RuntimeError(m+' previous worker stopped unexpectedly')
        time.sleep(6)
    assert cmd('squeue','-h','-j',new,'-o','%T')=='RUNNING'
    print(m,'verified checkpoint',s,'releasing',old,flush=True)
    sp.run(['scancel',old],check=True)
    for _ in range(160):
        if old not in cmd('squeue','-h','-u','buh','-o','%i').splitlines():break
        time.sleep(2)
    else:raise RuntimeError(m+' outgoing job still active')
    assert validate(m)==s
    (w/('start-'+new)).touch()
    print(m,'enabled',new,'at',s,flush=True)
with futures.ThreadPoolExecutor(5) as ex:list(ex.map(migrate,jobs))
