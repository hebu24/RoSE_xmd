import argparse,json,os,subprocess,sys,hashlib
from pathlib import Path
r=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('--steps',type=int,default=200000);p.add_argument('--horizon',type=int,default=160);p.add_argument('--seed',type=int,default=1);p.add_argument('--train-data');p.add_argument('--tag',default='');a=p.parse_args()
name=f'{a.task}_dp_r2_spatial_seed{a.seed}_h{a.horizon}_{a.steps}'+('_'+a.tag if a.tag else '')
data=r/'debug/data'/a.task
cmd=[sys.executable,str(r/'baseline_round2/source/train_dp.py'),'--env-id',a.task,'--exp-name',name,'--seed',str(a.seed),'--demo-path',a.train_data or str(data/'train.h5'),'--eval-demo-path',str(data/'eval.h5'),'--eval-demo-metadata-path',str(data/'eval.json'),'--num-demos','100','--num-eval-demos','80','--num-eval-episodes','80','--num-eval-envs','4','--total-iters',str(a.steps),'--batch-size','64','--lr','1e-4','--noise-model','Unet','--obs-mode','rgb','--control-mode','pd_ee_pose','--sim-backend','physx_cpu','--max-episode-steps',str(a.horizon),'--obs-horizon','2','--act-horizon','8','--pred-horizon','16','--eval-freq','5000','--save-freq','5000','--log-freq','100','--num-dataload-workers','0','--no-track','--no-capture-video']
env={k:v for k,v in os.environ.items() if not k.startswith('DP_')};env['DP_SPATIAL_ENCODER']='1'
out=r/'runs'/name;out.mkdir(parents=True,exist_ok=True)
(out/'protocol.json').write_text(json.dumps({'argv':cmd,'spatial':True,'rotation_conversion':False,'train_demos':100,'eval_demos':80,'horizon':a.horizon,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/'baseline_round2/source').glob('*.py')}},indent=2))
statefile=r/'baseline_round2'/f'{name}_status.json'
child=subprocess.Popen(cmd,cwd=r,env=env)
state={'run':name,'pid':child.pid,'state':'RUNNING'};statefile.write_text(json.dumps(state,indent=2));rc=child.wait();state.update(state='DONE' if rc==0 else 'FAILED',returncode=rc);statefile.write_text(json.dumps(state,indent=2));sys.exit(rc)
