"""Native two-stage checkpoint/optimizer resume on full-size IP with tiny updates."""
import json,os,subprocess,sys
from pathlib import Path
from worker import atomic
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
work=ROOT/'outputs/libero_resume_smoke_20261104';work.mkdir(exist_ok=True)
config=json.loads((HERE/'configs/ip_random.json').read_text())
config.update(output_dir=str(work/'phase1'),batch_size=2,num_workers=0,persistent_workers=False,prefetch_factor=2,steps=4,eval_freq=0,save_freq=2,log_freq=1)
config['dataset']['episodes']=[0,1]
first=work/'phase1.json';first.write_text(json.dumps(config,indent=2))
env=dict(os.environ);env['ROSE_MICROBATCH']='1';env['ROSE_STOP_AT_STEP']='2'
subprocess.run([sys.executable,str(HERE/'train.py'),'--config_path='+str(first)],env=env,check=True)
checkpoint=(work/'phase1/checkpoints/last').resolve();saved=checkpoint/'pretrained_model/train_config.json'
config=json.loads(saved.read_text());config.update(output_dir=str(work/'phase2'),resume=True)
config.pop('checkpoint_path',None);config['dataset'].update(root=str(ROOT/'data/libero_paper_20261104/refmix_train'),repo_id='local/libero10_500_refmix_train')
import shutil
seed=work/'seed'/checkpoint.name;shutil.copytree(checkpoint,seed,copy_function=os.link)
atomic(seed/'pretrained_model/train_config.json',config)
env.pop('ROSE_STOP_AT_STEP')
subprocess.run([sys.executable,str(HERE/'train.py'),'--config_path='+str(seed/'pretrained_model/train_config.json')],env=env,check=True)
rows=[json.loads(x) for x in (work/'phase2/logs/train_metrics.jsonl').read_text().splitlines()]
assert [r['step'] for r in rows]==[3,4],[r['step'] for r in rows]
(ROOT/'artifacts/libero_deployment_20261104/resume_smoke.json').write_text(json.dumps({'native_resume_steps':[3,4],'checkpoint':str(checkpoint),'full_size_ip':True},indent=2))
