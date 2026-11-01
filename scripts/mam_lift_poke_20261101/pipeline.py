"""Authorized single-GPU Lift/Poke MAM adaptation, durable data -> STPM -> IP queue."""
import argparse,datetime,fcntl,hashlib,importlib.metadata,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
p=argparse.ArgumentParser();p.add_argument('--task',required=True,choices=['LiftPegUpright-v1','PokeCube-v1']);p.add_argument('--gpu',required=True,choices=['0','1']);p.add_argument('--maniskill',type=Path,required=True);p.add_argument('--source',type=Path,required=True);a=p.parse_args()
work=ROOT/'outputs/mam_lift_poke_20261101'/a.task;work.mkdir(exist_ok=True,parents=True)
lock=(work/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
py=sys.executable
base=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
 VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',WANDB_MODE='disabled',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MPLCONFIGDIR=str(work/'matplotlib'))
for k in list(base):
 if k.startswith(('DP_', 'IP_')):del base[k]
base['PYTHONPATH']=os.pathsep.join(map(str,[HERE/'dependencies',HERE,a.maniskill.resolve()]))
state={'supervisor_pid':os.getpid(),'gpu':a.gpu,'task':a.task}
def record(status,stage,**kw):
 state.update(state=status,stage=stage,updated=datetime.datetime.now().astimezone().isoformat(),**kw)
 (work/'status.json').write_text(json.dumps(state,indent=2))
def run(name,cmd,env=None):
 if (work/f'{name}.done').exists():return
 with (work/f'{name}.log').open('a') as log:
  log.write('\n'+json.dumps(cmd)+'\n');log.flush()
  proc=subprocess.Popen(cmd,cwd=work,env=env or base,stdout=log,stderr=subprocess.STDOUT)
  record('RUNNING',name,pid=proc.pid,argv=cmd)
  rc=proc.wait()
 record('DONE' if rc==0 else 'FAILED',name,returncode=rc)
 if rc:raise RuntimeError(f'{name} exited {rc}')
 (work/f'{name}.done').write_text(json.dumps(state,indent=2))
def policy(smoke=False):
 tag='ip_smoke' if smoke else a.task+'_mam500_single128_md300k'
 data=work/'data';stpm=work/('stpm_smoke' if smoke else 'stpm')
 if (work/'runs'/tag).exists() and not (work/f'{tag}.done').exists():raise RuntimeError('Refusing existing run '+tag)
 args=dict(seed=1,cuda=True,track=False,capture_video=False,capture_video_freq=1,env_id=a.task,action_dim=7,
  demo_path=str(data/'train.h5'),test_demo_path=str(data/'eval.h5'),eval_demo_metadata_path=str(data/'eval.json'),
  action_norm_path=str(data/'train.h5'),stpm_ckpt_path=str(stpm/'checkpoints/reward_best.pt'),
  stpm_config_path=str(stpm/'config.yaml'),exp_name=tag,num_demos=1 if smoke else 500,
  total_iters=2 if smoke else 300000,batch_size=128,lr=5e-5,obs_horizon=2,act_horizon=8,pred_horizon=16,
  noise_model='Transformer',diffusion_step_embed_dim=64,dit_hidden_dim=512,dit_num_blocks=6,
  dit_dim_feedforward=2048,unet_dims=[256,512,1024],n_groups=8,
  long_window_backward_length=0,long_window_forward_length=32,short_window_horizon=0,
  mas_long_encode_mode='2DConv',mas_long_conv_output_dim=128,loss_mode='average',loss_mask_area_weight=0,
  log_freq=1 if smoke else 1000,eval_freq=2 if smoke else 5000,save_freq=2 if smoke else 5000,
  num_eval_episodes=1 if smoke else 20,num_eval_demos=1 if smoke else 20,num_eval_envs=1,
  max_episode_steps=220 if a.task=='LiftPegUpright-v1' else 160,control_mode='pd_ee_pose',obs_mode='rgb',sim_backend='physx_cpu',
  num_dataload_workers=0,torch_deterministic=True,inpainting=False)
 cmd=[py,str(HERE/'source/train_mam.py')]
 for k,v in args.items():
  flag=k.replace('_','-')
  if isinstance(v,bool):cmd+=['--'+('' if v else 'no-')+flag]
  else:cmd+=['--'+flag]+[str(x) for x in (v if isinstance(v,list) else [v])]
 (work/f'{tag}_protocol.json').write_text(json.dumps({'args':args,'global_batch':128,'world_size':1,
  'historical_global_batch':'unknown: original 6-rank trainer unavailable',
  'differences':['single GPU authorized','new STPM from local 100k config','new solver data: first600 replay sources; stock MAM split differs from DP split from640','STPM online mapping fixed to match sorted observation fields',
  'save latest every5k plus top3, rather than deleting all nonbest checkpoints','shared observations across mask copies; same labels and tensors'],
  'environment':{k:base[k] for k in ['PYTHONPATH','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS']},
  'source_sha256':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.rglob('*.py')},
  'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}},indent=2))
 run(tag,cmd)
try:
 run('prepare',[py,str(HERE/'prepare.py'),str(a.source.resolve()),str(work/'data'),'--task',a.task,'--maniskill',str(a.maniskill.resolve())])
 stpm_env=dict(base,PYTHONPATH=os.pathsep.join(map(str,[HERE/'STPM',a.maniskill.resolve()])) )
 run('stpm_smoke',[py,str(HERE/'STPM/train_STPM.py'),'--config',str(work/'stpm_smoke_config.yaml')],stpm_env)
 policy(True)
 run('stpm_train',[py,str(HERE/'STPM/train_STPM.py'),'--config',str(work/'stpm_config.yaml')],stpm_env)
 policy(False)
 record('PIPELINE_DONE','complete')
except Exception as exc:
 record('FAILED',state.get('stage','unknown'),error=repr(exc));raise
