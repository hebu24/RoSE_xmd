"""Audit 20 fixed 80-episode evaluations per corrected Figure 4 policy."""
import json
import math
from pathlib import Path
from statistics import mean

out = Path('/grogu/user/buh/outputs/rose-paper-dec10/fig4')
ops = Path(__file__).resolve().parent
reports = {}
for tag in ('0p5','0p2','7of15'):
    name='fig4_3D_points_'+tag
    cells={}
    for task in ('LiftPegUpright-v1','PickCube-v1','PokeCube-v1'):
        work=out/task
        archived=tag=='0p5' and task=='PokeCube-v1'
        history=ops/'poke05_archived.jsonl' if archived else work/'runs'/(name+'_rescaled')/'eval_metrics.jsonl'
        rows=[json.loads(line) for line in history.read_text().splitlines()]
        assert [r['iteration'] for r in rows]==list(range(5000,100001,5000))
        for r in rows:
            assert r['by_mask_slot']['3D_points#0']['num_episodes']==80 and 0<=r['success_once']<=1
        ranked=sorted(rows,key=lambda r:(-r['success_once'],r['iteration']))[:3]
        sr=mean(r['success_once'] for r in ranked)
        expected=0.9208333333333334 if archived else json.loads((work/(name+'.json')).read_text())['top3_sr']
        assert math.isclose(sr,expected,abs_tol=1e-8)
        cells[task]={'top3_sr_pct':100*sr,'steps':[r['iteration'] for r in ranked], 'history':str(history)}
    reports[tag]={'tasks':cells,'three_task_sr_pct':mean(c['top3_sr_pct'] for c in cells.values())}
p=out/'corrected.next'
p.write_text(json.dumps(reports,indent=2,allow_nan=False))
p.replace(out/'corrected.json')
