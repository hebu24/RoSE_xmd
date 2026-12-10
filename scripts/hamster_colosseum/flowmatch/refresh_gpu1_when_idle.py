"""One-time scheduler refresh only after drag training releases GPU1."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import bootstrap

UNIT='rose-hamster-3dfa-gpu1.service'


def eligible(state,pid,expected_pid,children,task='reach_and_drag'):
    return (pid==expected_pid and pid>0 and not children
            and state.get('task')==task
            and state.get('stage')=='waiting_external_rose_upload'
            and state.get('budget')==50000)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--expected-pid',type=int,required=True)
    parser.add_argument('--queue-sha256',required=True)
    parser.add_argument('--task',choices=['reach_and_drag','open_drawer'],default='reach_and_drag')
    parser.add_argument('--record',default='status_gpu1_refresh.json');args=parser.parse_args()
    assert Path(args.record).name==args.record
    statefile=bootstrap.BASE/'status_paired_1.json'
    record=bootstrap.BASE/args.record
    def status(stage,**fields):
        record.write_text(json.dumps(dict(stage=stage,time=time.time(),**fields),indent=2))
    while True:
        pid=int(subprocess.check_output(['systemctl','--user','show',UNIT,'--property=MainPID','--value']))
        if pid!=args.expected_pid:
            status('queue_changed_no_action',expected_pid=args.expected_pid,actual_pid=pid);return
        try:
            state=json.loads(statefile.read_text())
            children=Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(30);continue
        if eligible(state,pid,args.expected_pid,children,args.task):break
        status('waiting_training_to_release_gpu',pid=pid,queue=state,children=children)
        time.sleep(30)
    queue=bootstrap.HERE/'run_pipeline.py'
    assert hashlib.sha256(queue.read_bytes()).hexdigest()==args.queue_sha256
    # A ready checkpoint must be resumable and retain the frozen training code.
    import torch
    torch.set_num_threads(2)
    path=bootstrap.BASE/'tasks'/args.task/'3dfa/step_50000.pt'
    ck=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    assert ck['step']==50000 and ck['config']['demos']==100 and ck['config']['batch']==64
    assert all(k in ck for k in ('optimizer','rng','cuda_rng'))
    for tensor in ck['model'].values():assert torch.isfinite(tensor).all()
    for name,sha in ck['config']['source_sha256'].items():
        assert hashlib.sha256((bootstrap.HERE/name).read_bytes()).hexdigest()==sha
    checkpoint_sha=hashlib.sha256(path.read_bytes()).hexdigest();del ck
    # Recheck immediately before the mutation; never interrupt a live child.
    actual=int(subprocess.check_output(['systemctl','--user','show',UNIT,'--property=MainPID','--value']))
    current=json.loads(statefile.read_text())
    children=Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
    if not eligible(current,actual,args.expected_pid,children,args.task):
        status('state_changed_no_action',actual_pid=actual,queue=current,children=children);return
    status('restarting_idle_queue',old_pid=pid,checkpoint_sha256=checkpoint_sha)
    subprocess.run(['systemctl','--user','restart',UNIT],check=True)
    new_pid=int(subprocess.check_output(['systemctl','--user','show',UNIT,'--property=MainPID','--value']))
    assert new_pid>0 and new_pid!=pid
    status('idle_queue_restarted',old_pid=pid,new_pid=new_pid,checkpoint_sha256=checkpoint_sha,
           note='Loaded updated queue orchestration while idle; frozen sources unchanged.')


if __name__=='__main__':main()
