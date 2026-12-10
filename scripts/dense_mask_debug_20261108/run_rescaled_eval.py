import os,json,subprocess,sys,hashlib,datetime
from pathlib import Path
root=Path.cwd();work=root/'outputs/dense_mask_debug_20261108/PokeCube-v1_rescaled_eval';work.mkdir(parents=True,exist_ok=False)
base=root/'outputs/maniskill_paper_suite_20261102/PokeCube-v1';name='fig4_3D_points_0p5';cfg=json.loads((base/(name+'_protocol.json')).read_text())['args']
rank=json.loads((base/'runs'/name/'top3.json').read_text());best=max(rank,key=lambda x:x['success_once']);ck=base/'runs'/name/'checkpoints'/f"top_{best['iteration']}.pt";assert ck.is_file()
here=root/'scripts/maniskill_paper_suite_20261102';dit=root/'scripts/dit_stc_20261102'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',PYTHONUNBUFFERED='1',VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',ROSE_DIAGNOSTIC_CKPT=str(ck),PYTHONPATH=':'.join(map(str,[root/'scripts/dense_mask_debug_20261108/rescaled',here/'source',dit/'source',here/'dependencies',here,dit,root.parent/'ManiSkill'])))
state={'state':'RUNNING','pid':os.getpid(),'checkpoint':str(ck),'original_best':best,'original_args':cfg.copy(),'note':'Same EMA, original100-demo normalization, fixed80 eval sources/seed/horizon. Batch RNG grouping differs; no training.'}
repair=root/'outputs/dense_mask_debug_20261108/PokeCube-v1_rescaled_stpm'
assert json.loads((repair/'status.json').read_text())['state']=='DONE'
cfg['stpm_ckpt_path']=str(repair/'train100k/checkpoints/reward_best.pt')
cfg['stpm_config_path']=str(repair/'train100k/config.yaml')
assert Path(cfg['stpm_ckpt_path']).is_file()
for mode in ['stpm']:
 n=4;env['ROSE_TRACE_PROGRESS']=mode
 args=dict(cfg,exp_name=f'trace_{mode}',num_eval_envs=n,capture_video=False,track=False);env['ROSE_EVAL_ENVS']=str(n)
 cmd=[sys.executable,str(root/'scripts/dense_mask_debug_20261108/eval_rescaled.py')]
 for k,v in args.items():
  if isinstance(v,bool):cmd+=['--'+('' if v else 'no-')+k.replace('_','-')]
  elif v is not None:cmd+=['--'+k.replace('_','-')]+[str(x) for x in (v if isinstance(v,list) else [v])]
 state.update(stage=f'eval_{mode}',argv=cmd,updated=datetime.datetime.now().astimezone().isoformat())
 with (work/f'{mode}.log').open('x') as log:
  proc=subprocess.Popen(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT);state['child_pid']=proc.pid;(work/'status.json').write_text(json.dumps(state,indent=2));rc=proc.wait()
 state['returncode']=rc
 if rc:state['state']='FAILED';(work/'status.json').write_text(json.dumps(state,indent=2));raise SystemExit(rc)
state['state']='DONE';(work/'status.json').write_text(json.dumps(state,indent=2))
