"""Select the actual retained pretraining weights once the original fixed-50 CE check exits."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

here = Path(__file__).resolve().parent
out = Path('/grogu/user/buh/outputs/rose-paper-dec10')
work = out/'ip_random'
dest = work/'retained100_supplement'
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def write(name,value):
    p = dest/name
    tmp = p.with_suffix('.next')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(p)
def run(args):
    return subprocess.check_output(args,text=True).strip()

def ranking(rows):
    choices = {}
    for mode in ['plain','repaint']:
        for key in ['sr','ce']:
            steps = sorted(rows,key=lambda s:((-1 if key=='sr' else 1)*rows[s][mode][key],s))[:3]
            assert len(steps)==3
            choices[mode+'_'+key] = steps
    return choices

def compare(selected,allrows):
    return {choice:{'steps':steps,'means':{scope:{mode:{key:mean(rows[s][mode][key] for s in steps) for key in ['sr','ce','frame_ce']} for mode in ['plain','repaint']} for scope,rows in allrows.items()}} for choice,steps in selected.items()}

def points():
    norm = read(work/'ce_normalization.json')['fixed50']
    rows = {}
    for mode in ['plain','repaint']:
        for r in norm[mode]['curve']:
            e = r['episodes']
            assert len(e)==50
            rows.setdefault(r['step'],{})[mode] = dict(sr=100*mean(int(x['success']) for x in e),ce=r['declared_ce'],frame_ce=r['measured_ce'])
    assert sorted(rows)==list(range(5000,90001,5000))
    return rows

def accept(plan):
    retained = {}
    for step in plan['steps']:
        r = read(dest/f'{step:06d}'/'verified.json')
        assert r['step']==step and not r['short'] and r['hashes']==plan['weights'][str(step)]
        assert sha(Path(r['report']))==r['report_sha256'] and all(m['episodes']==100 and sha(Path(m['trace']))==m['sha256'] for m in r['modes'].values())
        retained[step]={mode:dict(sr=v['successes'],ce=v['metadata_ce'],frame_ce=v['frame_ce']) for mode,v in r['modes'].items()}
    fixed = points()
    common = {step:fixed[step] for step in retained}
    both = dict(fixed50=common,retained100=retained)
    full_ranking = ranking(fixed)
    outside = {name:[step for step in steps if step not in retained] for name,steps in full_ranking.items()}
    write('complete.json',dict(scope='IP random-mask pretraining only. Official phase-two results remain separate.',weights=len(retained),rollouts=200*len(retained),full_fixed50=compare(full_ranking,dict(fixed50=fixed)),outside_retained=outside,by_fixed50=compare(ranking(common),both),by_retained100=compare(ranking(retained),both),inputs_sha256=sha(dest/'plan.json')))

def schedule(plan):
    steps=plan['steps']
    missing=[i for i,s in enumerate(steps) if not (dest/f'{s:06d}'/'verified.json').exists()]
    if not missing:
        accept(plan)
        return
    if (dest/'array.json').exists() and not (dest/'jobs.json').exists():
        raise RuntimeError('The submitted array has an incomplete registration. Reconcile its job ID before scheduling the join.')
    if (dest/'jobs.json').exists():
        old=read(dest/'jobs.json')
        live=run(['squeue','-rh','-u','buh','-o','%A|%j']).splitlines()
        if any(line.endswith('|rose-paper-ip1-retained') or line.endswith('|rose-paper-ip1-retained-close') for line in live):
            return
        evidence=run(['sacct','--duplicates','-XnP','-j',old['array']+','+old['close'],'-o','JobID,State,ExitCode,NodeList'])
        write('previous-'+old['array']+'.json',dict(**old,accounting=evidence))
        raise RuntimeError('Inspect the recorded terminal jobs and verify completed weights before retrying missing indices')
    base=['sbatch','--parsable','--no-requeue','-x','grogu-3-20,grogu-3-30,grogu-1-20']
    # One GPU at a time across the retained set. The pretraining GPU is already released.
    opt=['--gres=gpu:1','-c4','--mem=36G','-t','05:00:00','-C','rtx3090|A6000Ada|A6000|A5000|6000Blackwell','--array='+','.join(map(str,missing))+'%1','-J','rose-paper-ip1-retained','-o',str(dest/'eval-%A_%a.log'),str(here/'ip_audit.sh')]
    from datetime import datetime,timedelta
    import re
    estimates={}
    times={}
    for p in ('dheld','all'):
        test=subprocess.run(['sbatch','--test-only',*base[2:],'-p',p,*opt],text=True,capture_output=True)
        estimates[p]=test.stdout+test.stderr
        hit=re.search(r'to start at ([\dT:-]{19})',estimates[p])
        if hit:times[p]=datetime.fromisoformat(hit[1])
    part='dheld,all' if not times else ('dheld' if 'dheld' in times and times['dheld']<=min(times.values())+timedelta(minutes=30) else min(times,key=times.get))
    array=run([*base,'-p',part,'-d','afterok:'+os.environ['SLURM_JOB_ID'],*opt])
    assert array.isdecimal()
    write('array.json',dict(array=array,indices=missing,predictions=estimates))
    close=run([*base,'-p','dheld,all','-d','afterok:'+array,'-c1','--mem=3G','-t','00:20:00','-J','rose-paper-ip1-retained-close','-o',str(dest/'close-%j.log'),'--wrap='+sys.executable+' '+str(here/'ip_audit_plan.py')+' accept'])
    write('jobs.json',dict(array=array,close=close,partition=part,indices=missing,predictions=estimates))

if __name__=='__main__':
    dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/'plan.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    if sys.argv[-1]=='accept':
        accept(read(dest/'plan.json'))
    else:
        assert read(out/'ip_random.done')['step']==90000
        fixed=points()
        ck=work/'checkpoints'
        assert int((ck/'last').resolve(strict=True).name)==90000
        weights={int(p.name):{f.name:sha(f) for f in (p/'pretrained_model').iterdir() if f.is_file()} for p in ck.iterdir() if p.name.isdigit()}
        assert 90000 in weights and all('model.safetensors' in v for v in weights.values())
        assert len(weights)>=3 and weights.keys()<=fixed.keys()
        plan=dict(steps=sorted(weights),weights={str(s):v for s,v in weights.items()},protocol='seed 1000, 100 official sources in each mode, 18 fixed-50 paired training rounds')
        if (dest/'plan.json').exists():assert read(dest/'plan.json')==plan
        else:write('plan.json',plan)
        schedule(plan)
