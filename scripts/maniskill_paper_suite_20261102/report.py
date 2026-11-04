"""Collect actual main-paper results, keeping incomplete checkpoint series explicit."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--mam-work',type=Path,required=True);a=p.parse_args()
work=ROOT/'outputs/maniskill_paper_suite_20261102'/a.task
out=work/'report';out.mkdir(exist_ok=True)
rows=[]
def add_jsonl(path,method,scope='training evaluation'):
 if path.exists():
  for line in path.read_text().splitlines():
   row=json.loads(line);row.update(method=method,source=str(path),scope=scope);rows.append(row)
for path in (work/'runs').glob('*/eval_metrics.jsonl'):add_jsonl(path,path.parent.name)
up=ROOT/'outputs/dit_stc_20261102'/a.task
for method in ['dit','stc']:add_jsonl(up/f'runs/{method}_500_md300k/eval_metrics.jsonl',method+'_joint')
if a.task=='PickCube-v1':
 for path in (ROOT/'outputs/ip_pick_debug_20261101/runs').glob('*fixed100/eval_metrics.jsonl'):
  add_jsonl(path,'IP_joint','corrected retained checkpoints only; historical60-point curve invalid')
else:
 for path in (a.mam_work/'runs').glob('*md300k/eval_metrics.jsonl'):add_jsonl(path,'IP_joint')
for path in work.glob('dit_repaint_*/metrics.json'):
 x=json.loads(path.read_text());rows.append({'method':'DiT_'+x['mode'],'checkpoint':x['checkpoint'],
  'success_once':x['metrics']['success_once'],'ce_all':x['ce']['ce_all'],'by_mask_slot':x['by_mask_slot'],
  'ce_by_mask_slot':x['ce_by_mask_slot'],'source':str(path),'scope':'retained checkpoint paired evaluation'})
(out/'all_results.json').write_text(json.dumps(rows,indent=2))
summary={}
for method in sorted({r['method'] for r in rows}):
 values=[r for r in rows if r['method']==method]
 best=sorted(values,key=lambda r:r.get('success_once',-1),reverse=True)[:3]
 summary[method]={'available_points':len(values),'mean_of_best_up_to3_available':float(np.mean([r['success_once'] for r in best])),
                  'points':best,'scope':sorted({r['scope'] for r in values})}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
with (out/'per_mask.csv').open('w') as f:
 writer=csv.writer(f);writer.writerow(['method','iteration','mask_slot','success_once','ce_all','scope'])
 for r in rows:
  for slot,v in r.get('by_mask_slot',{}).items():
   writer.writerow([r['method'],r.get('iteration',r.get('checkpoint','')),slot,v.get('success_once'),r.get('ce_by_mask_slot',{}).get(slot,{}).get('ce_all'),r['scope']])
fig,ax=plt.subplots(figsize=(7,4))
for method in ['IP_joint','stc_joint']:
 points=sorted([r for r in rows if r['method']==method and 'ce_all' in r and 'iteration' in r],key=lambda r:r['iteration'])
 if points:ax.plot([r['iteration'] for r in points],[r['ce_all'] for r in points],marker='o',label=method)
ax.set(xlabel='Training updates',ylabel='CE (existing implementation)',title=a.task+' — available checkpoints only')
if ax.lines:ax.legend()
fig.tight_layout();fig.savefig(out/'ce_available.png');plt.close(fig)
(out/'LIMITATIONS.md').write_text('Only observed checkpoints are reported. Pick IP original60-point curve is invalid due to the fixed STPM mapping bug. RePaint uses retained DiT Top3/latest, not the full historical checkpoint sequence. No interpolation or invented curve points. Existing CE divides each point distance by its visible dimension count; this differs from the un-divided norm written in the paper. See per-episode CE raw distances where available. Joint main-table and Figure5 aggregation scopes may differ; do not mix LIBERO results into this ManiSkill-only report.\n')
print('Wrote',out,flush=True)
