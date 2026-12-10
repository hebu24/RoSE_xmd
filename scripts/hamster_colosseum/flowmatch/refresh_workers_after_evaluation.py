"""One-time GPU1 worker refresh after frozen drag evaluation has finished."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import bootstrap

UNIT = 'rose-hamster-3dfa-gpu1.service'


def eligible(state, pid, expected_pid, commands):
    return (pid == expected_pid and pid > 0
            and state.get('task') == 'open_drawer'
            and state.get('stage') == '3dfa_training'
            and state.get('budget') == 50000
            and len(commands) == 1
            and '/flowmatch/train.py' in commands[0]
            and '/tasks/open_drawer/3dfa' in commands[0])


def inspect():
    pid = int(subprocess.check_output(['systemctl', '--user', 'show', UNIT, '-p', 'MainPID', '--value']))
    state = json.loads((bootstrap.BASE / 'status_paired_1.json').read_text())
    children = Path(f'/proc/{pid}/task/{pid}/children').read_text().split() if pid else []
    commands = [Path(f'/proc/{child}/cmdline').read_bytes().replace(b'\0', b' ').decode() for child in children]
    return state, pid, children, commands


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expected-pid', type=int, required=True)
    parser.add_argument('--queue-sha256', required=True)
    args = parser.parse_args()
    record = bootstrap.BASE / 'status_gpu1_workers_refresh.json'
    def status(stage, **fields):
        record.write_text(json.dumps(dict(stage=stage, time=time.time(), **fields), indent=2))
    checkpoint = bootstrap.BASE / 'tasks/open_drawer/3dfa/latest.pt'
    while True:
        try:
            state, pid, children, commands = inspect()
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(30)
            continue
        if pid != args.expected_pid:
            status('queue_changed_no_action', expected_pid=args.expected_pid, actual_pid=pid)
            return
        if eligible(state, pid, args.expected_pid, commands) and checkpoint.exists():
            break
        status('waiting_drawer_checkpoint_after_evaluation', pid=pid, queue=state, children=children)
        time.sleep(30)

    import torch
    torch.set_num_threads(2)
    queue = bootstrap.HERE / 'run_pipeline.py'
    assert hashlib.sha256(queue.read_bytes()).hexdigest() == args.queue_sha256
    assert '--workers 16' in subprocess.check_output(['systemctl', '--user', 'show', UNIT, '-p', 'ExecStart', '--value'], text=True)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    assert 2500 <= ck['step'] < 50000
    assert ck['config']['batch'] == ck['config']['microbatch'] == 64
    assert ck['config']['workers'] == 4
    assert all(k in ck for k in ('optimizer', 'rng', 'cuda_rng'))
    for name, sha in ck['config']['source_sha256'].items():
        assert hashlib.sha256((bootstrap.HERE / name).read_bytes()).hexdigest() == sha
    before_step = ck['step']
    del ck
    preserved = {}
    for task in ('close_laptop_lid', 'reach_and_drag'):
        work = bootstrap.BASE / 'tasks' / task
        for variant in ('3dfa_50000', '3dfa_50000_blank', 'rose_random', 'rose_random_blank', 'rose_specific', 'rose_specific_blank'):
            assert json.loads((work / 'evaluation' / f'test_{variant}' / 'summary.json').read_text())['episodes'] == 50
        for path in list((work / 'evaluation').rglob('*.json')) + list((work / 'evaluation').rglob('*.jsonl')) + list(work.glob('FINAL_*.json')):
            preserved[str(path.relative_to(bootstrap.BASE))] = hashlib.sha256(path.read_bytes()).hexdigest()
    evidence = bootstrap.BASE / 'gpu1_workers_preserved_results.json'
    evidence.write_text(json.dumps(preserved, indent=2))
    current, actual, children, commands = inspect()
    if not eligible(current, actual, args.expected_pid, commands):
        status('state_changed_no_action', actual_pid=actual, queue=current)
        return
    status('stopping_drawer_trainer_to_checkpoint', old_pid=pid, old_step=before_step, children=children)
    subprocess.run(['systemctl', '--user', 'stop', UNIT], check=True)
    assert not any(Path(f'/proc/{child}').exists() for child in children)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    assert before_step <= ck['step'] < 50000
    assert all(k in ck for k in ('optimizer', 'rng', 'cuda_rng'))
    for tensor in ck['model'].values():
        assert torch.isfinite(tensor).all()
    for state in ck['optimizer']['state'].values():
        for tensor in state.values():
            if torch.is_tensor(tensor):
                assert torch.isfinite(tensor).all()
    saved_step = ck['step']
    del ck
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    subprocess.run(['systemctl', '--user', 'start', UNIT], check=True)
    new_pid = int(subprocess.check_output(['systemctl', '--user', 'show', UNIT, '-p', 'MainPID', '--value']))
    assert new_pid > 0 and new_pid != pid
    status('queue_restarted_workers16', old_pid=pid, new_pid=new_pid, saved_step=saved_step,
           checkpoint_sha256=sha, preserved_results=str(evidence), preserved_files=len(preserved),
           note='Verify actual resumed throughput and preserved result hashes at next inspection.')


if __name__ == '__main__':
    main()
