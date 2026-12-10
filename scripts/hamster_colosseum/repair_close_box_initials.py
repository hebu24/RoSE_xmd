"""Version the unfinished close_box validation reset protocol, before any test.

Keep all legacy inputs/plans/partial outcomes. No training or checkpoint changes.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from pipeline import BASE,SCRIPTS,run


def main():
    work=BASE/'tasks/close_box';data=BASE/'data/close_box'
    marker=work/'RESET_MIGRATION_DONE.json'
    if marker.exists():print('Reset migration already completed; do not repeat');return
    if (work/'FINAL_PROTOCOL.json').exists() or list((work/'evaluation').glob('test_*')):
        raise RuntimeError('Test already frozen/started; cannot replace this experiment')
    archive=work/'reset_seed_only_archived_0900'
    if archive.exists():raise RuntimeError('Partial migration archive exists; inspect before resuming')
    def status(stage):
        (work/'status_repair.json').write_text(json.dumps(dict(stage=stage,time=time.time(),protocol='named_initial_state_v1')))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0')
    for split,start,count in [('val',10000,20),('test',20000,50)]:
        status(f'collecting_{split}_initial_states')
        target=data/f'{split}_named_v1'
        run(['bash',SCRIPTS/'run_sim.sh',SCRIPTS/'collect.py','--task','close_box','--initial-only',
             '--reset-snapshot','--start',start,'--count',count,'--output',target],work/f'repair_collect_{split}.log',env)
        assert len(list(target.glob('*.npz')))==count
        for seed in range(start,start+count):
            scene=np.load(target/f'{seed:06d}.npz');state_path=target/str(scene['reset_state_file'])
            assert str(scene['reset_protocol'])=='named_initial_state_v1'
            assert hashlib.sha256(state_path.read_bytes()).hexdigest()==str(scene['reset_state_sha256'])
    status('verifying_all_validation_initial_states')
    run(['bash',SCRIPTS/'run_sim.sh',SCRIPTS/'verify_reset_snapshots.py','--task','close_box',
         '--inputs',data/'val_named_v1','--output',BASE/'validation/close_box_named_reset_gate'],work/'repair_verify.log',env)
    assert json.loads((BASE/'validation/close_box_named_reset_gate/summary.json').read_text())['verified']==20
    status('archiving_previous_reset_protocol')
    archive.mkdir();(work/'repair_source').mkdir(exist_ok=True)
    for name in ('collect.py','evaluate.py','cached_reset.py','scene_snapshot.py'):
        shutil.copy2(SCRIPTS/name,work/'repair_source'/name)
    for split in ('val','test'):
        (data/split).rename(archive/f'data_{split}')
        (data/f'{split}_named_v1').rename(data/split)
    for name in ('plans','evaluation'):
        if (work/name).exists():(work/name).rename(archive/name)
    records=list((archive/'evaluation/val_random').glob('[0-9]*.json'))
    evidence=dict(reason='Seed-only reset could not reproduce cached scene10012 after five attempts',
                  old_validation_planned=20,old_validation_completed=len(records),old_validation_pending=20-len(records),
                  old_validation_successes=sum(json.loads(p.read_text())['success'] for p in records),
                  old_test_completed=0,new_validation_planned=20,new_test_planned_per_variant=50,
                  new_protocol='named_initial_state_v1',no_policy_or_training_change=True,time=time.time())
    (archive/'SUPERSEDED.json').write_text(json.dumps(evidence,indent=2))
    marker.write_text(json.dumps(evidence,indent=2));status('ready_for_new_validation')
    subprocess.run(['systemctl','--user','restart','rose-hamster-train-gpu0.service'],check=True)


if __name__=='__main__':main()
