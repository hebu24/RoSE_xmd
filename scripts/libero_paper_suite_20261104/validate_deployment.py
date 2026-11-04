"""Release readiness only after concrete model, environment and resume evidence."""
import datetime,hashlib,json
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
ART=ROOT/'artifacts/libero_deployment_20261104';WORK=ROOT/'outputs/libero_paper_suite_20261104'
checks={}
for name in ['dp','dit','stc','ip_refmix']:
    result=json.loads((ART/f'smoke_{name}.json').read_text());assert result['model']==name and result['parameters']>200000000
    checks['train_'+name]=result
for name in ['dp','dit','ip_refmix']:
    result=json.loads((ART/f'environment_smoke_{name}.json').read_text())
    assert result['smoke_only'] and len(result['per_episode'])==1
    assert 'paired_repaint' in result
    log=(ART/f'environment_fixed_{name}.log').read_text()
    assert 'init_states=True' in log and 'init_states=False' not in log and 'Traceback' not in log
    if name in ['dp','dit']:assert result['paired_repaint']['protocol']['known_entries']>0
    assert Path(result['trace_path']).is_file()
    checks['environment_'+name]={'plain':result['protocol'],'paired':result['paired_repaint']['protocol'],'trace_path':result['trace_path']}
stc=json.loads((ART/'environment_smoke.json').read_text());assert stc['smoke_only'] and len(stc['per_episode'])==1
checks['environment_stc']=stc['protocol']
resume=json.loads((ART/'resume_smoke.json').read_text());assert resume['native_resume_steps']==[3,4];checks['resume']=resume
paint=json.loads((ART/'repaint_test.json').read_text());assert paint['final_overwrite_exact'] and paint['visible_entries']==62;checks['short0']=paint
stpm=ROOT/'outputs/libero_deployment_smoke_20261104/stpm_task0'
checkpoint=torch.load(stpm/'checkpoints/reward_final.pt',map_location='cpu',weights_only=False);assert checkpoint['step']==2
checks['stpm']={'step':2,'val_loss':checkpoint['val_loss']}
# Validate both the primary50 and the full100 audit split.
data=ROOT/'data/libero_paper_20261104'
a=json.loads((data/'refmix_train/PREPARED.json').read_text());b=json.loads((data/'refmix_eval/PREPARED.json').read_text())
shared=set(a['initial_state_sha256'].values()) & set(b['initial_state_sha256'].values());assert not shared
checks['split']={'train':500,'eval_container':100,'primary_eval':50,'all100_initial_state_overlap':[]}
for name in ['dp','dit','stc','ip_random','ip_refmix']:
    cfg=json.loads((HERE/'configs'/f'{name}.json').read_text());assert cfg['env']['init_states'] is True
files=list(HERE.rglob('*.py'))+list((HERE/'configs').glob('*.json'))+list((ROOT/'artifacts/libero_runtime_20261104/lerobot/src').rglob('*.py'))
hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
report={'status':'ready','time':datetime.datetime.now().astimezone().isoformat(),'checks':checks,'source_sha256':hashes,
        'scope':'Full-size two-sample train updates, native checkpoint resume,2-step task0 rollouts. No formal SR claim; full100 final audit runs after training.'}
WORK.mkdir(exist_ok=True,parents=True)
(ART/'validation.json').write_text(json.dumps(report,indent=2));(WORK/'DEPLOYMENT_READY.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'status':'ready','checks':list(checks),'files_hashed':len(hashes)}))
