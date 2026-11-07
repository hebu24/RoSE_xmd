"""Serial, durable main-paper follow-up jobs; never preempt existing training."""
import argparse,datetime,fcntl,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DIT=ROOT/'scripts/dit_stc_20261102'
p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--gpu',required=True)
p.add_argument('--maniskill',type=Path,required=True);p.add_argument('--mam-work',type=Path,required=True)
p.add_argument('--archive-host',help='Move only new completed checkpoint copies to verified remote archive')
p.add_argument('--resume-existing',action='store_true',help='Explicitly resume an unfinished policy from its native latest checkpoint')
p.add_argument('--auxiliary-masks',action='store_true',help='Second lane: wait for STPM, then claim independent masks in reverse order')
a=p.parse_args();a.mam_work=a.mam_work.resolve()
work=ROOT/'outputs/maniskill_paper_suite_20261102'/a.task;work.mkdir(parents=True,exist_ok=True)
upstream=ROOT/'outputs/dit_stc_20261102'/a.task
lane_dir=work/'parallel' if a.auxiliary_masks else work
lane_dir.mkdir(parents=True,exist_ok=True)
lock=(lane_dir/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env={k:v for k,v in os.environ.items() if not k.startswith(('IP_','DP_','STC_'))}
env.update(CUDA_VISIBLE_DEVICES=a.gpu,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1',
 HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
env['PYTHONPATH']=os.pathsep.join(map(str,[HERE/'source',DIT/'source',HERE/'dependencies',HERE,DIT,a.maniskill.resolve()]))
state={'task':a.task,'gpu':a.gpu,'supervisor_pid':os.getpid(),'completed':[],'auxiliary_masks':a.auxiliary_masks}
def record(status,stage,**kw):
 state.update(state=status,stage=stage,updated=datetime.datetime.now().astimezone().isoformat(),**kw)
 tmp=lane_dir/'status.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(lane_dir/'status.json')
def run(name,cmd,child_env=env):
 if (work/(name+'.done')).exists():return
 with (work/(name+'.log')).open('a') as log:
  log.write(json.dumps(cmd)+'\n');log.flush()
  proc=subprocess.Popen(cmd,cwd=work,env=child_env,stdout=log,stderr=subprocess.STDOUT)
  record('RUNNING',name,pid=proc.pid,argv=cmd);rc=proc.wait()
 if rc:raise RuntimeError(f'{name} exited {rc}')
 (work/(name+'.done')).write_text(json.dumps({'returncode':0,'argv':cmd},indent=2))
def flags(cfg):
 out=[]
 for k,v in cfg.items():
  key=k.replace('_','-')
  if isinstance(v,bool):out+=['--'+('' if v else 'no-')+key]
  elif v is not None:out+=['--'+key]+[str(x) for x in (v if isinstance(v,list) else [v])]
 return out
def archive(name):
 if not a.archive_host:return
 folder=work/'runs'/name/'checkpoints'
 if not folder.exists():return
 files=list(folder.glob('*.pt'))
 if not files:return
 remote='/home/hebu/code/RoSE_xmd/outputs/paper_suite_archive/'+a.task+'/'+name+'/checkpoints'
 subprocess.run(['ssh','-o','BatchMode=yes',a.archive_host,'mkdir','-p',remote],check=True,timeout=60)
 subprocess.run(['rsync','-a',str(folder)+'/',a.archive_host+':'+remote+'/'],check=True,timeout=600)
 hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 code='import pathlib,hashlib,json; p=pathlib.Path('+repr(remote)+'); print(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.glob("*.pt")}))'
 result=subprocess.run(['ssh','-o','BatchMode=yes',a.archive_host,'/home/hebu/code/RoSE_xmd/.venv/bin/python','-c',"'"+code.replace("'","'\"'\"'")+"'"],check=True,capture_output=True,text=True,timeout=120)
 verified=json.loads(result.stdout)
 if any(verified.get(k)!=v for k,v in hashes.items()):raise RuntimeError('Archive hash mismatch; local checkpoints retained')
 (folder/'REMOTE_ARCHIVE.json').write_text(json.dumps({'host':a.archive_host,'directory':remote,'sha256':hashes},indent=2))
 # Only remove duplicate copies produced by THIS worker, after SHA256 equality.
 for f in files:f.unlink()
def train(job,name):
 locks=work/'job_locks';locks.mkdir(exist_ok=True)
 with (locks/(name+'.lock')).open('a') as job_lock:
  try:fcntl.flock(job_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:
   record('WAITING_PARALLEL',name,pid=None)
   fcntl.flock(job_lock,fcntl.LOCK_EX)
  if (work/(name+'.done')).exists():return
  _train_locked(job,name)
def _train_locked(job,name):
 kind=job['kind'];single=kind=='single_mask'
 if (work/(name+'.done')).exists():return
 if (work/'runs'/name).exists():
  latest=work/'runs'/name/'checkpoints/latest.pt'
  if not a.resume_existing or not latest.is_file():
   raise RuntimeError('Refusing unfinished existing run without explicit resume and latest checkpoint '+name)
 if single:
  data=work/'mask_data'/name
  run(name+'_prepare',[sys.executable,str(HERE/'prepare100.py'),'--mam-work',str(a.mam_work),'--work',str(work),
    '--mask-type',job['mask_type'],'--ratio',str(job['ratio']),'--tag',name])
  original=list(a.mam_work.glob('*md300k_protocol.json'));assert len(original)==1
  cfg=json.loads(original[0].read_text())['args']
  cfg.update(exp_name=name,demo_path=str(data/'train.h5'),test_demo_path=str(data/'eval.h5'),
    eval_demo_metadata_path=str(data/'eval.json'),action_norm_path=str(data/'train.h5'),
    stpm_ckpt_path=str(work/'fig4_stpm/checkpoints/reward_best.pt'),stpm_config_path=str(work/'fig4_stpm/config.yaml'),
    num_demos=100,num_eval_demos=80,num_eval_episodes=80,total_iters=100000,batch_size=64,lr=1e-4,
    eval_freq=5000,save_freq=5000,exp_name_unused=None)
  cfg.pop('exp_name_unused')
  source=HERE/'source/train_single.py'
 else:
  cfg=json.loads((upstream/'dit_500_md300k_protocol.json').read_text())['args']
  cfg['exp_name']=name
  if kind=='dp500':cfg['noise_model']='Unet'
  else:
   data=work/'fig4_data';cfg.update(demo_path=str(data/'train.h5'),eval_demo_path=str(data/'eval.h5'),
    eval_demo_metadata_path=str(data/'eval.json'),num_demos=100,num_eval_demos=80,num_eval_episodes=80,
    total_iters=100000,batch_size=64,lr=1e-4,eval_freq=5000,save_freq=5000)
  source=DIT/'source/train_dp.py'
 (work/(name+'_protocol.json')).write_text(json.dumps({'job':job,'args':cfg,'world_size':1,
  'source_sha256':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.rglob('*.py')},
  'notes':['Figure4 policy budget from arXiv2.2:100k/batch64/lr1e-4','Other policy settings inherited from20261028 guide',
    'New100/80 split shared across Figure4 masks and DiT','100-demo STPM newly trained;100k budget from prior reproduction config',
    'Single-card implementation and simulator differences remain; no historical-data identity claim']},indent=2))
 run(name,[sys.executable,str(source)]+flags(cfg));archive(name)
def repaint(name):
 run_dir=upstream/'runs/dit_500_md300k';ckdir=run_dir/'checkpoints'
 checkpoints=sorted(ckdir.glob('top_*.pt'))+[ckdir/'latest.pt']
 assert checkpoints and all(p.exists() for p in checkpoints)
 for ckpt in checkpoints:
  for plain in [True,False]:
   label=name+'_'+ckpt.stem+('_plain' if plain else '_repaint')
   cmd=[sys.executable,str(HERE/'repaint_eval.py'),'--checkpoint',str(ckpt),'--dit-run',str(run_dir),
    '--mam-work',str(a.mam_work),'--output',str(work/label),'--sources','20']
   if plain:cmd+=['--plain']
   run(label,cmd)
 (work/(name+'.done')).write_text(json.dumps({'checkpoints':[str(x) for x in checkpoints],
   'scope':'Paired plain/RePaint evaluation of retained DiT Top3/latest, not every historical checkpoint'}))
try:
 while True:
  s=json.loads((upstream/'status.json').read_text())
  if s['state']=='PIPELINE_DONE':break
  if s['state']=='FAILED':raise RuntimeError('Upstream DiT/STC failed')
  os.kill(s['supervisor_pid'],0);record('WAITING_UPSTREAM','dit_stc',upstream=str(upstream/'status.json'));time.sleep(30)
 jobs=[j for j in json.loads((HERE/'catalog.json').read_text())['jobs'] if j['task']==a.task]
 if a.auxiliary_masks:
  while not (work/'fig4_stpm100.done').exists():
   main=json.loads((work/'status.json').read_text())
   if main['state']=='FAILED':raise RuntimeError('Primary lane failed before STPM completion')
   os.kill(main['supervisor_pid'],0)
   record('WAITING_STPM','fig4_stpm100',pid=None);time.sleep(30)
  jobs=list(reversed([j for j in jobs if j['kind']=='single_mask']))
 for job in jobs:
  name=job['id'].split('__',1)[1]
  if (work/(name+'.done')).exists():
   if job['kind'] in ['single_mask','dit100','dp500']:archive(name)
   state['completed'].append(name);continue
  if shutil.disk_usage(work).free<6*1024**3:raise RuntimeError('Less than6GiB free; retain all data and stop before next job')
  if job['kind'] in ['single_mask','dit100','dp500']:train(job,name)
  elif job['kind']=='repaint':repaint(name)
  elif job['kind']=='prepare100':run(name,[sys.executable,str(HERE/'prepare100.py'),'--mam-work',str(a.mam_work),'--work',str(work)])
  elif job['kind']=='stpm100':
   child_env=dict(env,PYTHONPATH=os.pathsep.join(map(str,[DIT/'STPM',a.maniskill.resolve()])))
   run(name,[sys.executable,str(DIT/'STPM/train_STPM.py'),'--config',str(work/'fig4_stpm_config.yaml')],child_env)
  elif job['kind']=='report':run(name,[sys.executable,str(HERE/'report.py'),'--task',a.task,'--mam-work',str(a.mam_work)])
  else:raise ValueError(job['kind'])
  state['completed'].append(name);record('DONE',name)
 record('PIPELINE_DONE','complete')
except Exception as exc:
 record('FAILED',state.get('stage','startup'),error=repr(exc));raise
