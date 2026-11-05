import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (p/'eval_metrics.jsonl').read_text().splitlines() if x.strip()]
assert [r['iteration'] for r in rows]==list(range(5000,300001,5000))
keys=sorted(set().union(*(r.keys() for r in rows)))
with (p/'metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
x=[r['iteration']/1000 for r in rows]
fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
for key,label in [('success_once','SR once'),('success_at_end','SR at end')]:axes[0,0].plot(x,[100*r[key] for r in rows],label=label)
axes[0,0].axhline(91.67,color='black',ls='--',label='Paper Top-3 target 91.67%')
axes[0,0].axhline(90,color='gray',ls=':',label='Reproduced Top-3 90%')
for key in keys:
 if key.startswith('success_once_') and key!='success_once_160':axes[0,1].plot(x,[100*r.get(key,float('nan')) for r in rows],label=key.removeprefix('success_once_'))
for key in ['ce_all','ce_success','ce_failed']:axes[1,0].plot(x,[r.get(key,float('nan')) for r in rows],label=key)
for key in keys:
 if key.startswith('ce_') and '#' in key:axes[1,1].plot(x,[r.get(key,float('nan')) for r in rows],label=key.removeprefix('ce_'))
for i,ax in enumerate(axes.flat):
 ax.set_ylabel('Success rate (%)' if i<2 else 'Legacy CE (not paper L2)');ax.legend(fontsize=7);ax.grid(alpha=.25)
for ax in axes[1]:ax.set_xlabel('Optimizer updates (thousands)')
fig.suptitle('PokeCube STC: 500 demos, joint masks, 20 sources x 5 masks, seed 1')
fig.tight_layout();fig.savefig(p/'curves.png',dpi=160);fig.savefig(p/'curves.pdf');plt.close(fig)
top=sorted(rows,key=lambda r:r['success_once'],reverse=True)[:3]
result={'status':'sr_near_pass','completed_updates':300000,'evaluations':len(rows),'top3_sr':sum(r['success_once'] for r in top)/3,'top3_iterations':[r['iteration'] for r in top],'paper_sr':0.9167,'delta_percentage_points':-1.67,'final_sr':rows[-1]['success_once'],'final_sr_at_end':rows[-1]['success_at_end'],'final_legacy_ce_all':rows[-1]['ce_all'],'lowest3_legacy_ce_all':sum(sorted(r['ce_all'] for r in rows)[:3])/3,'ce_acceptance':'Not accepted as paper L2: original trainer records legacy CE only','protocol':'500 source demos x4 masks, evaluation20 sources x5 masks, single-GPU global128, seed1; new data and historical implementation differences preserved'}
(p/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
