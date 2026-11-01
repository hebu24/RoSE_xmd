import argparse,json,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];BASE=ROOT/'scripts/ip_pick_md20261028';OLD=ROOT/'outputs/ip_pick_md20261028'
p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='latest.pt');p.add_argument('--mode',default='stpm',choices=['stpm','time','fixed']);p.add_argument('--sources',type=int,default=4);p.add_argument('--tag',required=True);a=p.parse_args()
w=ROOT/'outputs/ip_pick_debug_20261101';r=w/'runs'/a.tag
if r.exists():raise RuntimeError('Refusing overwrite '+str(r))
cfg=json.loads((OLD/'PickCube_ip500_single128_md300k_protocol.json').read_text())['args']
cfg.update(exp_name=a.tag,num_demos=1,num_eval_demos=a.sources,num_eval_episodes=a.sources,eval_freq=1,save_freq=0,total_iters=1)
cmd=[sys.executable,str(HERE/'source/train_mam.py')]
for k,v in cfg.items():
 flag=k.replace('_','-')
 if isinstance(v,bool):cmd+=['--'+('' if v else 'no-')+flag]
 elif v is not None:cmd+=['--'+flag]+[str(x) for x in (v if isinstance(v,list) else [v])]
env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[HERE,BASE/'dependencies',BASE,Path('/home/hebu/code/mam/ManiSkill')])),
 OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',
 IP_EVAL_CKPT=str(OLD/'runs/PickCube_ip500_single128_md300k/checkpoints'/a.checkpoint),IP_PROGRESS_MODE=a.mode,IP_FIXED_STPM_LAYOUT='1' if a.mode=='fixed' else '0')
with (w/f'{a.tag}.log').open('x') as log:
 child=subprocess.Popen(cmd,cwd=w,env=env,stdout=log,stderr=subprocess.STDOUT)
 state={'pid':child.pid,'state':'RUNNING','argv':cmd,'checkpoint':env['IP_EVAL_CKPT'],'mode':a.mode}
 status=w/f'{a.tag}.status.json';status.write_text(json.dumps(state,indent=2));rc=child.wait();state.update(state='DONE' if rc==0 else 'FAILED',returncode=rc);status.write_text(json.dumps(state,indent=2));raise SystemExit(rc)
