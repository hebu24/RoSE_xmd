"""One pass over the four named Blackwell parents; stdout goes to the Takeshi journal."""
import json
import subprocess
from pathlib import Path
from statistics import mean

work = Path('/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20')
methods = {'dp':(4283279,200000,40),'dit':(4283280,200000,40),'stc':(4283281,300000,150),'ip_refmix':(4283283,180000,18)}
def output(*args):
    return subprocess.check_output(args, universal_newlines=True).strip()
def queue(*args):
    return output('squeue','-h','-u','buh',*args).splitlines()
pending = False
for m,(job,goal,rounds) in methods.items():
    done=work/f'{m}.done.json'
    name=f'rose-paper-repaired-bw-{m}'
    steps=queue('-s','-o','%i %j')
    parents=queue('-o','%i %j %T')
    allocated=f'{job} {name} RUNNING' in parents
    children=[s for s in steps if s.startswith(f'{job}.') and s.split()[0].split('.')[-1] not in {'batch','extern'}]
    pending |= not done.exists() or bool(allocated and children)
    if done.exists():
        receipt=json.loads(done.read_text())
        assert (receipt['step'], receipt['rounds'])==(goal,rounds)
        rows=[json.loads(x) for x in (work/m/'logs/eval_metrics.jsonl').read_text().splitlines()]
        interval=2000 if m=='stc' else 5000
        assert [r['step'] for r in rows]==list(range(goal-(rounds-1)*interval,goal+1,interval))
        for mode in (['plain'] if m=='stc' else ['plain','paired_repaint']):
            metrics=[r['metrics'] if mode=='plain' else r['metrics'][mode] for r in rows]
            assert all(len({ep['mam_episode_index'] for ep in v['per_episode']})==50 for v in metrics)
            sr=mean(sorted(v['overall']['pc_success'] for v in metrics)[-3:])
            ce=mean(sorted(v['overall']['ce_l2_all'] for v in metrics)[:3])
            print(m,mode,'Top3 SR',sr,'CE(all)',ce,flush=True)
        if allocated and not children:
            subprocess.run(['scancel','--user=buh','--name='+name,str(job)],check=True)
            print('released',job,m,flush=True)
    elif allocated and not children and not any(s.endswith(' rose-repair-'+m) for s in steps):
        if any(m in item.split()[1].split('-') or item.split()[1].endswith('-'+m) for item in parents if item.split()[0] != str(job) and 'rose' in item):
            print('Possible alternate allocation; leaving existing work alone',m,flush=True)
            continue
        import shutil
        ck=(work/m/'checkpoints/last').resolve(strict=True)
        assert (ck/'training_state/optimizer_state.safetensors').stat().st_size and int(ck.name)<goal
        if shutil.disk_usage(work).free<10*1024**3:
            raise RuntimeError('Insufficient free storage')
        from datetime import datetime
        if any(work.glob(f'{m}-resume24-{job}-{ck.name}-*.log')):
            print('Previous attempt from same checkpoint requires inspection',m,flush=True)
            continue
        f=work/f"{m}-resume24-{job}-{ck.name}-{datetime.now():%H%M%S}.log"
        with f.open('x') as log:
            subprocess.Popen(['srun',f'--jobid={job}','--overlap','--exact','-n1','-c12','--mem=112G',f'--job-name=rose-repair-{m}','bash','/home/buh/rose-paper-dec10/ops/repair-dec20/run.sh',m],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
        print('submitted resume',m,ck.name,str(f),flush=True)
    else:
        print(m,'allocation active',allocated,'steps',children,flush=True)

if pending:
    raise SystemExit(75)
