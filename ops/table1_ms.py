"""ManiSkill Table 1 per-task and equal-weight three-task metrics."""
import json
import math
import sys
from pathlib import Path
from statistics import mean
from fig5 import collect, tasks, steps, out

targets = {'stc':([72.67,65.67,91.67],.041),
           'ip':([100.,90.33,87.67],.023),
           'repaint':([95.80,82.13,62.20],.014)}

def paired_check(pair, mode, report):
    episodes=json.loads((pair/report/'per_episode_ce.json').read_text())
    meta=json.loads((pair/report/'metrics.json').read_text())
    assert len(episodes)==meta['episodes']==100
    assert all(e['num_known_points']>0 for e in episodes)
    sr=mean(float(e['success_once']) for e in episodes)
    ce=mean(e['point_error_raw_mean'] for e in episodes)
    assert math.isclose(sr,meta['metrics']['success_once'],abs_tol=1e-6)
    assert math.isclose(ce,meta['ce_l2']['ce_all'],abs_tol=1e-7)
    assert all(math.isfinite(e['point_error_raw_mean']) and e['point_error_raw_mean']>=0 for e in episodes)
    assert meta['mode']==mode and len(set(meta['reset_seeds']))==20
    return (meta['source_indices'],meta['reset_seeds'],meta['seed'])

def summarize(rows):
    assert [r['step'] for r in rows]==steps
    top=sorted(rows,key=lambda r:(-r['success_once'],r['step']))[:3]
    low=sorted(rows,key=lambda r:(r['ce_all_l2'],r['step']))[:3]
    return dict(sr_pct=mean(r['success_once'] for r in top)*100,sr_steps=[r['step'] for r in top],
                ce_all_l2=mean(r['ce_all_l2'] for r in low),ce_steps=[r['step'] for r in low],
                ce_at_sr_steps=mean(r['ce_all_l2'] for r in top))

def main():
    report={}
    for i,task in enumerate(tasks):
        work=out/'joint'/task
        curves=collect(task)
        for step in steps:
            pair=work/'paired'/f'{step:06d}'
            receipt=json.loads((pair/'paired.json').read_text())
            assert paired_check(pair,'plain',receipt['reports']['plain'])==paired_check(pair,'repaint',receipt['reports']['repaint'])
        for method in targets:
            result=summarize(curves[method])
            result['sr_difference_pp']=result['sr_pct']-targets[method][0][i]
            result['review_sr']=abs(result['sr_difference_pp'])>3
            report.setdefault(method,{'by_task':{}})['by_task'][task]=result
    for method,entry in report.items():
        scores=list(entry['by_task'].values())
        entry['sr_pct']=mean(s['sr_pct'] for s in scores)
        entry['ce_all_l2']=mean(s['ce_all_l2'] for s in scores)
        entry['paper_ce_all']=targets[method][1]
        entry['ce_difference']=entry['ce_all_l2']-entry['paper_ce_all']
    path=out/'table1_maniskill.next'
    path.write_text(json.dumps(report,indent=2,allow_nan=False))
    path.replace(out/'table1_maniskill.json')

if __name__=='__main__':
    main()
