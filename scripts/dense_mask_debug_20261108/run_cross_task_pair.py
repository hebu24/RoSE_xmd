"""Queue Lift/Pick fixed-policy old/new STPM pairs after GPU0's original lane."""
import ast
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
debug = root/'scripts/dense_mask_debug_20261108'
here = root/'scripts/maniskill_paper_suite_20261102'
dit = root/'scripts/dit_stc_20261102'
work = root/'outputs/dense_mask_debug_20261108/CrossTask_rescaled_pair'
inputs = json.loads((root/'artifacts/reproduction_check_20261108/hourly_2200/pair_inputs.json').read_text())
for entry in inputs.values():
    assert (root/entry['checkpoint']).is_file()
    for key in ['demo_path','test_demo_path','eval_demo_metadata_path','action_norm_path','stpm_ckpt_path','stpm_config_path']:
        assert Path(entry['args'][key]).is_file(), key
work.mkdir(parents=True, exist_ok=False)
state = {'state':'WAITING', 'pid':os.getpid(), 'gpu':0, 'completed':[]}

def record():
    state['updated'] = datetime.datetime.now().astimezone().isoformat()
    tmp=work/'status.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(work/'status.json')

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

try:
    for task in ['LiftPegUpright-v1','PickCube-v1']:
        repair=root/'outputs/dense_mask_debug_20261108'/f'{task}_rescaled_stpm'
        state.update(state='WAITING',stage=task,child_pid=None)
        deadline=time.monotonic()+24*3600
        while True:
            lane=json.loads((root/'outputs/maniskill_paper_suite_20261102/LiftPegUpright-v1/status.json').read_text())
            stpm=json.loads((repair/'status.json').read_text()) if (repair/'status.json').exists() else {}
            if lane.get('state')=='FAILED' or stpm.get('state')=='FAILED':
                raise RuntimeError('Prerequisite failed; inspect before continuing')
            free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if lane.get('state')=='PIPELINE_DONE' and stpm.get('state')=='DONE' and free>=12000:break
            if time.monotonic()>deadline:raise TimeoutError('Pair prerequisites exceeded24h')
            state['dependencies']={'original_lift':lane.get('state'),'corrected_stpm':stpm.get('state'),'gpu0_free_mib':free}
            record();time.sleep(30)
        saved=inputs[task];ck=root/saved['checkpoint'];assert ck.is_file()
        records={};seeds={}
        for mode in ['original','rescaled']:
            folder=work/task/mode;folder.mkdir(parents=True,exist_ok=False)
            cfg=saved['args'].copy()
            cfg.update(exp_name=f'pair_{mode}',num_eval_envs=4,capture_video=False,track=False)
            if mode=='rescaled':
                cfg.update(stpm_ckpt_path=str(repair/'train100k/checkpoints/reward_best.pt'),
                           stpm_config_path=str(repair/'train100k/config.yaml'))
            paths=[here/'source',dit/'source',here/'dependencies',here,dit,root.parent/'ManiSkill']
            if mode=='rescaled':paths.insert(0,debug/'rescaled')
            env={k:v for k,v in os.environ.items() if not k.startswith('ROSE_')}
            env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',PYTHONUNBUFFERED='1',
                VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',ROSE_DIAGNOSTIC_CKPT=str(ck),
                ROSE_TRACE_PROGRESS='stpm',PYTHONPATH=':'.join(map(str,paths)))
            command=[sys.executable,str(debug/('eval_rescaled.py' if mode=='rescaled' else 'eval_only.py'))]
            for key,value in cfg.items():
                if isinstance(value,bool):command.append('--'+('' if value else 'no-')+key.replace('_','-'))
                elif value is not None:command+=['--'+key.replace('_','-')]+[str(v) for v in (value if isinstance(value,list) else [value])]
            evidence={'args':cfg,'argv':command,'policy_sha256':sha(ck),'stpm_sha256':sha(cfg['stpm_ckpt_path']),
                      'source_protocol_sha256':saved['original_protocol_sha256']}
            (folder/'protocol.json').write_text(json.dumps(evidence,indent=2))
            state.update(state='RUNNING',stage=f'{task}/{mode}',argv=command)
            with (folder/'eval.log').open('x') as log:
                proc=subprocess.Popen(command,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT)
                state['child_pid']=proc.pid;record();rc=proc.wait()
            assert rc==0, f'{task}/{mode} exit{rc}'
            metric_file=folder/'runs'/cfg['exp_name']/'eval_metrics.jsonl'
            metrics=[json.loads(line) for line in metric_file.read_text().splitlines()]
            assert len(metrics)==1 and metrics[0]['num_eval_envs']==4
            assert sum(v['num_episodes'] for v in metrics[0]['by_mask_slot'].values())==80
            records[mode]=dict(metrics=metrics[0],protocol=evidence)
            seeds[mode]=ast.literal_eval(re.search(r'eval_reset_seeds=(\[[^\]]+\])',(folder/'eval.log').read_text()).group(1))
        assert seeds['original']==seeds['rescaled'] and len(seeds['original'])==80
        assert records['original']['protocol']['policy_sha256']==records['rescaled']['protocol']['policy_sha256']
        result={'task':task,'same_policy_and_80_seeds':True,'modes':records,
                'scope':'Single retained-policy pairing only, not full training Top3 or paper aggregate acceptance.'}
        (work/task/'comparison.json').write_text(json.dumps(result,indent=2))
        state['completed'].append(result);record()
    state.update(state='DONE',child_pid=None);record()
except BaseException as exc:
    state.update(state='FAILED',error=repr(exc));record();raise
