"""Release only completed, hash-verified local copies of shared observations."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import local_rose_worker as worker


def verify_local(data, manifest, remote_hashes):
    expected={row['file']:row['projected_sha256'] for row in manifest['records']}
    assert len(expected)==100 and expected==remote_hashes
    files=sorted(data.glob('*.h5'))
    assert {p.name for p in files}==set(expected)
    # Verify every file before removing any; a failed hash retains all copies.
    for p in files:
        assert p.parent==data and hashlib.sha256(p.read_bytes()).hexdigest()==expected[p.name]
    return files


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--task',choices=['close_laptop_lid','close_box','slide_block_to_target','reach_and_drag','basketball_in_hoop'],required=True)
    args=parser.parse_args();data=worker.BASE/'rose_inputs'/args.task
    work=worker.BASE/'tasks'/args.task/'rose'
    receipt=json.loads((work/'UPLOAD_READY.json').read_text());assert receipt['task']==args.task
    remote=f'{worker.REMOTE}/outputs/hamster_colosseum/flowmatch'
    assert json.loads(subprocess.check_output(['ssh','takeshi','cat',f'{remote}/tasks/{args.task}/rose/UPLOAD_READY.json']))==receipt
    manifest=json.loads((data/'PROJECTION.json').read_text())
    assert manifest==receipt['shared_projection']
    assert json.loads(subprocess.check_output(['ssh','takeshi','cat',f'{remote}/rose_inputs/{args.task}/PROJECTION.json']))==manifest
    process_args=subprocess.check_output(['ps','-eo','args'],text=True).splitlines()
    assert not any('hamster_colosseum/train.py' in line and str(data) in line for line in process_args)
    weights=subprocess.check_output(['ssh','takeshi',f'cd {remote}/tasks/{args.task}/rose && sha256sum *.pt'],text=True)
    assert {name:sha for sha,name in (line.split() for line in weights.splitlines())}==receipt['sha256']
    output=subprocess.check_output(['ssh','takeshi',f'cd {remote}/rose_inputs/{args.task} && sha256sum *.h5'],text=True)
    hashes={name:sha for sha,name in (line.split() for line in output.splitlines())}
    record=data/'REMOTE_ONLY_PROJECTION.json'
    if record.exists() and not list(data.glob('*.h5')):
        previous=json.loads(record.read_text())
        expected={row['file']:row['projected_sha256'] for row in manifest['records']}
        assert previous['status']=='released' and previous['task']==args.task
        assert len(expected)==100 and hashes==expected=={r['name']:r['sha256'] for r in previous['files']}
        print(json.dumps(dict(task=args.task,status='already_released_remote_reverified')));return
    files=verify_local(data,manifest,hashes)
    audit=dict(task=args.task,time=time.time(),remote=f'{remote}/rose_inputs/{args.task}',
               files=[dict(name=p.name,sha256=hashes[p.name],bytes=p.stat().st_size) for p in files],
               bytes=sum(p.stat().st_size for p in files),status='verified_before_release')
    record.write_text(json.dumps(audit,indent=2))
    for p in files:p.unlink()
    audit['status']='released';audit['finished']=time.time();record.write_text(json.dumps(audit,indent=2))
    print(json.dumps(dict(task=args.task,files=len(files),bytes=audit['bytes'],status=audit['status'])))


if __name__=='__main__':main()
