"""Wait for the corrected Pick STPM, verify its transfer, then use local GPU0."""
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from omegaconf import OmegaConf

root=Path(__file__).resolve().parents[2]
remote='/home/hebu/code/RoSE_xmd'
relative='outputs/dense_mask_debug_20261108/PickCube-v1_rescaled_stpm'
work=root/'outputs/dense_mask_debug_20261108/pick_local_policy_queue'
work.mkdir(parents=True,exist_ok=False)
state={'state':'WAITING','stage':'remote_Pick_STPM_DONE','pid':os.getpid()}
def record():
    state['updated']=datetime.datetime.now().astimezone().isoformat()
    tmp=work/'status.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(work/'status.json')
def query(code):
    proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lab-takeshi',remote+'/.venv/bin/python','-'],input=code,text=True,capture_output=True,timeout=90,check=True)
    return json.loads(proc.stdout)
try:
    local=json.loads((root/'outputs/maniskill_paper_suite_20261102/PickCube-v1/status.json').read_text())
    assert local['state']=='PIPELINE_DONE'
    deadline=time.monotonic()+12*3600
    while True:
        status=query('import pathlib,json;print(pathlib.Path('+repr(remote+'/'+relative+'/status.json')+').read_text())')
        if status['state']=='DONE':break
        if status['state']=='FAILED':raise RuntimeError('Remote corrected Pick STPM failed')
        if time.monotonic()>deadline:raise TimeoutError('Remote corrected Pick STPM wait')
        record();time.sleep(30)
    dest=root/relative
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'train100k/checkpoints').mkdir(parents=True)
    for suffix,target in [('status.json',dest/'status.json'),('train100k/config.yaml',dest/'train100k/config.remote.yaml'),('train100k/checkpoints/reward_best.pt',dest/'train100k/checkpoints/reward_best.pt')]:
        subprocess.run(['rsync','-a','lab-takeshi:'+remote+'/'+relative+'/'+suffix,str(target)],check=True)
    checkpoint=dest/'train100k/checkpoints/reward_best.pt'
    with checkpoint.open('rb') as f:
        digest=hashlib.sha256()
        for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
    expected=query('import hashlib,json;print(json.dumps(hashlib.sha256(open('+repr(remote+'/'+relative+'/train100k/checkpoints/reward_best.pt')+',"rb").read()).hexdigest()))')
    assert digest.hexdigest()==expected
    cfg=OmegaConf.load(dest/'train100k/config.remote.yaml')
    before=OmegaConf.to_container(cfg,resolve=True)
    for field in ['repo_id','state_norm_path','output_dir']:
        cfg.general[field]=str(cfg.general[field]).replace(remote,str(root))
    cfg.encoders.vision_ckpt=str(root.parent/'ManiSkill/pretrained/clip-vit-base-patch32')
    assert Path(cfg.general.repo_id).is_file() and Path(cfg.general.state_norm_path).is_file()
    OmegaConf.save(cfg,dest/'train100k/config.yaml')
    (work/'transfer_audit.json').write_text(json.dumps({'remote_sha256':expected,'local_sha256':digest.hexdigest(),'before':before,'after':OmegaConf.to_container(cfg,resolve=True),'note':'Remote STPM DONE snapshot imported; no local STPM process. Data/normalizer/CLIP equality verified in hourly2100.'},indent=2))
    command=[sys.executable,str(root/'scripts/dense_mask_debug_20261108/run_rescaled_policy.py'),'--task','PickCube-v1','--gpu','0']
    with (work/'launch.log').open('x') as log:
        proc=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
        state.update(state='RUNNING',stage='Pick_full_policy100k',child_pid=proc.pid,argv=command);record();rc=proc.wait()
    state['returncode']=rc
    assert rc==0
    state['state']='DONE';record()
except BaseException as exc:
    state.update(state='FAILED',error=repr(exc));record();raise
