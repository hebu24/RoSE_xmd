"""Compact pipeline status, progress and Top-3 readout."""
import argparse,json,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
for f in sorted(a.root.glob('*/status.json')):
    x=json.loads(f.read_text()); stage=x.get('stage','')
    row={'task':x.get('task'),'state':x['state'],'stage':stage,'pid':x.get('pid')}
    log=f.parent/(stage+'.log')
    if log.exists():
        with log.open('rb') as stream:
            stream.seek(max(0,log.stat().st_size-16000));tail=stream.read().decode(errors='replace')
        if stage=='replay':
            ids=re.findall(r'Replaying traj_(\d+)',tail)
            row['recent_trajectory_ids']=sorted(set(map(int,ids)))
        elif stage in ('smoke','dp500_md300k'):
            matches=re.findall(r'(\d+)/'+('2' if stage=='smoke' else '300000')+r'\s+\[([^\]]+)\]',tail)
            row['progress']=matches[-1] if matches else None
        row['error_tail']=tail[-1200:] if x['state']=='FAILED' else None
    print(json.dumps(row,ensure_ascii=False))
