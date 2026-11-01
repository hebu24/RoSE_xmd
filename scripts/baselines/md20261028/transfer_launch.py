"""Wait for one local collection, validate 640 episodes, transfer and launch remotely."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time
import h5py

p=argparse.ArgumentParser()
p.add_argument('--task',required=True)
p.add_argument('--pid',required=True,type=int)
p.add_argument('--gpu',required=True)
a=p.parse_args()
root=Path(__file__).resolve().parents[3]
base=root/'outputs/baselines/md20261028/local_collection'
status=base/f'{a.task}_transfer_status.json'
def write(state,**kw):
    status.write_text(json.dumps({'state':state,'task':a.task,'updated':time.time(),**kw},indent=2))
try:
    write('WAIT_COLLECTION',pid=a.pid)
    while Path(f'/proc/{a.pid}/stat').exists():
        if Path(f'/proc/{a.pid}/stat').read_text().split()[2]=='Z': break
        time.sleep(10)
    folder=base/a.task
    raw=folder/a.task/'motionplanning/trajectory.h5'
    meta=json.loads(raw.with_suffix('.json').read_text())
    assert len(meta['episodes'])==640, len(meta['episodes'])
    seeds=[e['episode_seed'] for e in meta['episodes']]
    assert len(set(seeds))==640 and min(seeds)>=290000
    with h5py.File(raw) as f:
        assert len([k for k in f if k.startswith('traj_')])==640
        for e in meta['episodes']:
            g=f['traj_'+str(e['episode_id'])]
            assert g['success'][:].any()
    remote='/home/hebu/code/RoSE_xmd'
    destination=remote+'/outputs/baselines/md20261028/local_collection/'
    write('TRANSFER')
    subprocess.run(['ssh','lab-takeshi','mkdir -p '+shlex.quote(destination)],check=True)
    subprocess.run(['rsync','-az',str(folder),'lab-takeshi:'+destination],check=True)
    # Verify transport, including raw data and JSON, before remote execution.
    import hashlib
    for path in [raw,raw.with_suffix('.json')]:
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        rp=remote+'/'+str(path.relative_to(root))
        result=subprocess.check_output(['ssh','lab-takeshi','sha256sum '+shlex.quote(rp)],text=True)
        assert result.split()[0]==h
    cmd=[remote+'/.venv/bin/python',remote+'/scripts/baselines/md20261028/pipeline.py',
        '--task',a.task,'--gpu',a.gpu,'--maniskill','/home/hebu/code/ManiSkill',
        '--source-raw',remote+'/'+str(raw.relative_to(root))]
    log='/tmp/rose_md_'+a.task+'_pipeline.log'
    launch='cd '+shlex.quote(remote)+' ; nohup '+shlex.join(cmd)+' > '+shlex.quote(log)+' 2>&1 < /dev/null & echo $!'
    subprocess.run(['ssh','lab-takeshi',launch],check=True)
    write('REMOTE_LAUNCHED',argv=cmd,log=log)
except Exception as exc:
    write('FAILED',error=repr(exc))
    raise
