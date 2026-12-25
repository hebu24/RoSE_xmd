import json, os, subprocess as sp, sys, time
from pathlib import Path
root=Path('/home/buh/rose-paper-dec10')
out=Path('/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20')
jobs={'dp':('4281007','batch'), 'dit':('4281008','batch'), 'stc':('4278751','4'), 'ip_random':('4278753','3')}
read=lambda p:json.loads(p.read_text())
def cmd(*a):return sp.check_output(a,text=True).strip()
def ckpt(m):
    d=(out/m/'checkpoints/last').resolve(strict=True)
    k=int(d.name)
    t=d/'training_state'
    assert read(t/'training_step.json')['step']==read(t/'scheduler_state.json')['last_epoch']==k
    assert all((t/f).stat().st_size>0 for f in ('optimizer_state.safetensors','rng_state.safetensors','paper_sampler.pt','optimizer_param_groups.json'))
    assert (d/'pretrained_model/model.safetensors').stat().st_size
    p=out/m/'logs/eval_metrics.jsonl'
    rows=[json.loads(l)['step'] for l in p.read_text().splitlines()] if p.exists() else []
    freq=read(out/(m+'.json'))['eval_freq']
    if rows!=list(range(freq,k+1,freq)) or any(int(x.name)>k for x in d.parent.glob('[0-9]*') if x.name.isdigit()):return 0
    return k
if sys.argv[1]=='setup':
    assert all(cmd('squeue','-j',j,'-h','-o','%j %T')==f'rose-repair-{m} RUNNING' for m,(j,_) in jobs.items())
    assert all(ckpt(m)>0 for m in ('dp','dit'))
    f=out/'microbatch-handoff.json'
    tmp=f.with_suffix('.next');tmp.write_text(json.dumps({m:j+'-'+s for m,(j,s) in jobs.items()}));tmp.replace(f)
    for m in ('dp','dit'):
        j,_=jobs[m]
        new=cmd('sbatch','--parsable','-p','dheld','-x','grogu-4-23','--gres=gpu:1','--constraint=3080ti|rtx3090','-c8','--mem=84G','-t','10-00:00:00','--dependency=afterany:'+j,'-J','rose-repair-'+m,'-o',str(out/(m+'-fast-%j.log')),str(root/'ops/repair-dec20/run.sh'),m)
        print(m,'replacement',new,'old checkpoint',ckpt(m),flush=True)
        sp.run(['scancel',j],check=True)
else:
    m=sys.argv[1]; j,s=jobs[m]; assert s!='batch'
    target={'stc':3000,'ip_random':4000}[m]
    while True:
        try:
            saved = ckpt(m)
        except (FileNotFoundError, json.JSONDecodeError):
            saved = 0
        if saved >= target:
            break
        time.sleep(3)
    assert 'Name=rose-repair-'+m in cmd('scontrol','show','step',j+'.'+s)
    print(m,'switch at',ckpt(m),flush=True)
    sp.run(['scancel',j+'.'+s],check=True)
    while j+'.'+s in cmd('squeue','-s','-h','-j',j,'-o','%i').splitlines():time.sleep(2)
    assert cmd('squeue','-h','-j',j,'-o','%T')=='RUNNING'
    with (out/(m+'-fast-'+j+'.log')).open('a') as log:
        p=sp.Popen(['srun','--overlap','--jobid='+j,'-c5','-n1','--job-name=rose-repair-'+m,'/bin/bash',str(root/'ops/repair-dec20/run.sh'),m],start_new_session=True,stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT)
        print(m,'new step launcher PID',p.pid,flush=True)
