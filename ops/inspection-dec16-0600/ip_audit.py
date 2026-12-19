"""Fixed-reference retained evaluation for random-mask pretraining, separate from refmix results."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys

ops = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ops))
from trace_ce import check, verify_identity

out = Path('/grogu/user/buh/outputs/rose-paper-dec10')
visit = out/'inspection-20261216T0600'
suite = ops.parent/'scripts/libero_paper_suite_20261104'
data = Path('/grogu/user/buh/data/rose-paper-dec10/source/libero10_500_train')
supplement = out/'ip_random/retained100_supplement'
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,value):
    tmp = p.with_suffix('.next')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(p)

# Pending Slurm jobs retain their original shell script. Redirect the first
# tmpfs-based allocation to the verified disk-backed evaluation entry.
if subprocess.check_output(['stat','-f','-c','%T',os.environ['TMPDIR']],text=True).strip() in ('tmpfs','ramfs'):
    script = Path(__file__).with_name('ip_audit.sh')
    os.execv('/bin/bash',['bash',str(script)])

job = os.environ['SLURM_JOB_ID']
smoke = os.environ.get('ROSE_IP_AUDIT_SMOKE') == '1'
if smoke:
    stage = read(visit/'smoke-stage.json')
    assert stage['host']==os.environ['SLURMD_NODENAME']
    source = Path(stage['dir'])/'smoke'
    assert source.parent.parent==Path('/scratch/buh') and source.parent.name.startswith('rose-paper-dec10-ip2-')
    expected = read(ops/'inspection-dec16-0600/smoke-files.json')['smoke']
    assert stage['files']['smoke']==expected
    step, n, target = 2, 1, visit/'ip-audit-smoke'
else:
    plan = read(supplement/'plan.json')
    step = plan['steps'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
    expected = plan['weights'][str(step)]
    source = out/'ip_random/checkpoints'/f'{step:06d}'/'pretrained_model'
    n, target = 100, supplement/f'{step:06d}'

target.mkdir(parents=True,exist_ok=True)
lock = (target/'audit.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
marker = target/'verified.json'
if marker.exists():
    old = read(marker)
    assert old['hashes']==expected and sha(Path(old['report']))==old['report_sha256']
    assert all(sha(Path(r['trace']))==r['sha256'] for r in old['modes'].values())
    sys.exit(0)
ck = Path(os.environ['TMPDIR'])/'ip-eval-weight'
shutil.copytree(source,ck)
assert {p.name:sha(p) for p in ck.iterdir() if p.is_file()}==expected
cfg = read(ck/'train_config.json')
assert cfg['seed']==1000 and cfg['eval']['start_seed']==100000 and cfg['policy']['type']=='mam'
assert not cfg['policy']['use_sc'] and len(cfg['policy']['stpm_paths'])==10
assert cfg['dataset']['repo_id']=='local/libero10_500_train' and cfg['batch_size']==96
if not smoke:
    assert Path(cfg['dataset']['root']).resolve()==data.resolve() and cfg['steps']==180000 and cfg['eval_freq']==5000
attempt = target/('allocation-'+job)
attempt.mkdir()
cfg['dataset']['root']=str(data)
cfg['output_dir']=str(attempt)
write(ck/'train_config.json',cfg)
stats = read(data/'meta/stats.json')['mam.mas_action_absolute']
bounds = read(ops/'official-source-check.json')['training']['source/libero10_500_train']
assert stats['min']==bounds['declared_min'] and stats['max']==bounds['declared_max']
report = attempt/'report.json'
subprocess.run([sys.executable,str(suite/'evaluate.py'),'--checkpoint',str(ck),'--output',str(report),'--episodes',str(n)],check=True)
r = read(report)
ids = []
modes = {}
for name, part in [('plain',r),('repaint',r['paired_repaint'])]:
    assert part['protocol']['repaint']==(name=='repaint') and not part['protocol']['baseline']
    verify_identity(part,list(range(n)),read(ops/'official_eval_identity.json'))
    rows = check(part,stats,measured=bounds)
    assert len(rows)==n and part['overall']['n_episodes']==n
    ids.append([tuple(e[k] for k in ('mam_episode_index','source_episode_id','task_id','init_state_id','mask_type_slot','diffusion_seed')) for e in part['per_episode']])
    trace = Path(part['trace_path'])
    assert attempt in trace.parents
    modes[name]=dict(episodes=n,successes=sum(e['success'] for e in rows),metadata_ce=mean(e['declared_ce'] for e in rows),frame_ce=mean(e['measured_ce'] for e in rows),trace=str(trace),sha256=sha(trace))
assert ids[0]==ids[1]
write(marker,dict(job=job,step=step,short=smoke,hashes=expected,evaluator=sha(suite/'evaluate.py'),runtime=sha(suite/'paper_eval.py'),report=str(report),report_sha256=sha(report),modes=modes))
if smoke:
    # This directory holds only the hash-checked, disposable mirror of the local two-update test.
    assert {p.name:sha(p) for p in source.iterdir()}==expected
    for k in expected:
        (source/k).unlink()
    source.rmdir()
    source.parent.rmdir()
