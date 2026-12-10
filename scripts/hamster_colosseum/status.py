"""Hourly read-only health snapshot, independent of the agent wake-up channel."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import socket
import subprocess

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/hamster_colosseum'
TASKS=['close_box','open_drawer','close_laptop_lid','slide_block_to_target','basketball_in_hoop','reach_and_drag']


def command(args):
    r=subprocess.run(args,capture_output=True,text=True,timeout=20)
    return dict(returncode=r.returncode,stdout=r.stdout.strip(),stderr=r.stderr.strip())


def snapshot():
    result=dict(host=socket.gethostname(),time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                disk_free_gb=shutil.disk_usage(ROOT).free/1024**3,
                gpu=command(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.free','--format=csv,noheader']),
                services=command(['systemctl','--user','list-units','--all','--plain','--no-legend','rose-hamster*']),tasks={})
    for task in TASKS:
        work=BASE/'tasks'/task;data=BASE/'data'/task/'train'
        state=dict(demos=len(list(data.glob('*.h5'))),statuses={},training_done=(work/'policy/TRAINING_DONE.json').exists(),
                   initial_scenes={split:len(list((data.parent/split).glob('*.npz'))) for split in ('val','test')})
        for path in work.glob('status_*.json'):
            try:state['statuses'][path.name]=json.loads(path.read_text())
            except json.JSONDecodeError:state['statuses'][path.name]='being_updated'
        metrics=work/'policy/metrics.jsonl'
        if metrics.exists():
            with metrics.open('rb') as f:
                f.seek(max(0,metrics.stat().st_size-8192));lines=f.read().splitlines()
            for line in reversed(lines):
                try:state['latest_metric']=json.loads(line);break
                except json.JSONDecodeError:continue
        state['validation']={}
        for path in (work/'evaluation').glob('*/summary.json'):
            try:state['validation'][path.parent.name]=json.loads(path.read_text())
            except json.JSONDecodeError:continue
        state['episodes']={}
        for folder in sorted((work/'evaluation').glob('*')):
            if not folder.is_dir() or not folder.name.startswith(('val_','test_')):continue
            start,count=(10000,20) if folder.name.startswith('val_') else (20000,50)
            records=[]
            for seed in range(start,start+count):
                path=folder/f'{seed:06d}.json'
                if path.exists():records.append(json.loads(path.read_text()))
            attempts=[];log=folder/'attempts.jsonl'
            if log.exists():
                for line in log.read_text().splitlines():
                    try:attempts.append(json.loads(line))
                    except json.JSONDecodeError:continue
            resets=[];reset_log=folder/'reset_attempts.jsonl'
            if reset_log.exists():
                for line in reset_log.read_text().splitlines():
                    try:resets.append(json.loads(line))
                    except json.JSONDecodeError:continue
            state['episodes'][folder.name]=dict(planned=count,completed=len(records),pending=count-len(records),
                successes=sum(bool(r['success']) for r in records),
                invalid_plans=sum(r['status']=='invalid_plan' for r in records),
                policy_action_errors=sum(len(r.get('action_errors',[])) for r in records),
                infrastructure_errors=sum(r['status']=='infrastructure_error' for r in attempts),
                reset_scene_mismatches=sum(r['status']=='scene_mismatch' for r in resets))
        result['tasks'][task]=state
    reproduction=BASE/'flowmatch'
    if reproduction.exists():
        result['flowmatch']={'queues':{},'tasks':{}}
        for path in reproduction.glob('status_*.json'):
            try:result['flowmatch']['queues'][path.name]=json.loads(path.read_text())
            except json.JSONDecodeError:continue
        for task in TASKS:
            data=reproduction/'data'/task/'train';work=reproduction/'tasks'/task
            state={'shared_demos':len(list(data.glob('*.h5'))),'cached_features':len(list((reproduction/'features'/task).glob('*.h5'))),
                   'data_ready':(data/'DATA_DONE.json').exists(),'training':{},'evaluation':{}}
            projection=reproduction/'rose_inputs'/task
            if (projection/'PROJECTION.json').exists():
                state['projected_rose_demos']=len(list(projection.glob('*.h5')))
                state['projected_rose_provenance']=str(projection/'PROJECTION.json')
                if (projection/'REMOTE_ONLY_PROJECTION.json').exists():
                    released=json.loads((projection/'REMOTE_ONLY_PROJECTION.json').read_text())
                    state['projected_rose_remote_storage']=dict(status=released['status'],remote=released['remote'],verified_files=len(released['files']))
            if (work/'status_local.json').exists():
                state['local_worker']=json.loads((work/'status_local.json').read_text())
            for policy in ('3dfa','rose'):
                path=work/policy/'metrics.jsonl'
                if path.exists():
                    with path.open('rb') as f:
                        f.seek(max(0,path.stat().st_size-8192));lines=f.read().splitlines()
                    for line in reversed(lines):
                        try:state['training'][policy]=json.loads(line);break
                        except json.JSONDecodeError:continue
            for folder in (work/'evaluation').glob('*'):
                if not folder.is_dir():continue
                count=20 if folder.name.startswith('val_') else 50
                records=list(folder.glob('[0-9]*.json'))
                state['evaluation'][folder.name]={'planned':count,'completed':len(records),'pending':count-len(records)}
                if (folder/'summary.json').exists():state['evaluation'][folder.name]['summary']=json.loads((folder/'summary.json').read_text())
            result['flowmatch']['tasks'][task]=state
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--collect-remote',action='store_true');a=p.parse_args()
    record=snapshot()
    if a.collect_remote:
        remote=command(['ssh','-o','ConnectTimeout=10','takeshi','python3 /home/hebu/code/RoSE_xmd/scripts/hamster_colosseum/status.py'])
        record=dict(local=record,remote=json.loads(remote['stdout']) if remote['returncode']==0 else remote)
        dest=BASE/'monitor/health';dest.mkdir(parents=True,exist_ok=True)
        name=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json'
        (dest/name).write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
