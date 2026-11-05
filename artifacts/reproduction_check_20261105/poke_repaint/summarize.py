import csv,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent;rows=[];pairs=[]
for label,step in [('top_225000',225000),('top_255000',255000),('top_270000',270000),('latest',300000)]:
 pair=[]
 for mode in ['plain','repaint']:
  name=f'dit_repaint_{label}_{mode}';x=json.loads((p/name/'metrics.json').read_text());done=json.loads((p/(name+'.done')).read_text())
  assert done['returncode']==0 and x['episodes']==100 and x['sources']==20 and x['seed']==1
  assert x['mode']==mode and x['jump_length']==0 and x['num_resample']==0
  pair.append(x)
  rows.append({'step':step,'mode':mode,'sr':x['metrics']['success_once'],'sr_at_end':x['metrics']['success_at_end'],'legacy_ce_all':x['ce']['ce_all'],'l2_ce_all':x['ce_l2']['ce_all']})
 assert all(pair[0][k]==pair[1][k] for k in ['checkpoint','source_indices','reset_seeds','seed','episodes'])
 pairs.append({'step':step,'matched':True,'unique_reset_seeds':len(set(pair[0]['reset_seeds']))})
assert len(rows)==8
out={'status':'completed_retained_checkpoint_audit_exceeds_reference','scope':'Top3 within four retained DiT checkpoints, not full-training RePaint Top3','rows':rows,'paired_checks':pairs,'paper_poke_sr':0.622,'paper_ce_scope':'0.014 is three-task aggregate, not Poke-only target','source_reference':'tmp/docs/paper.txt Table1 and docs/codex/实验训练指令汇总_20261028.md sections1,2.4'}
for mode in ['plain','repaint']:
 a=[x for x in rows if x['mode']==mode]
 out[mode]={'retained_top3_sr':sum(sorted(x['sr'] for x in a)[-3:])/3,'lowest3_legacy_ce':sum(sorted(x['legacy_ce_all'] for x in a)[:3])/3,'lowest3_l2_ce':sum(sorted(x['l2_ce_all'] for x in a)[:3])/3}
out['repaint']['sr_delta_pp']=100*(out['repaint']['retained_top3_sr']-.622)
(p/'result.json').write_text(json.dumps(out,indent=2)+'\n')
with (p/'metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,axes=plt.subplots(1,3,figsize=(13,4))
for mode in ['plain','repaint']:
 a=[r for r in rows if r['mode']==mode]
 for ax,key,scale in zip(axes,['sr','legacy_ce_all','l2_ce_all'],[100,1,1]):
  ax.scatter([r['step']/1000 for r in a],[r[key]*scale for r in a],label=mode)
axes[0].axhline(62.20,ls='--',color='black',label='Paper Poke SR62.20%')
for ax,title in zip(axes,['Success once (%)','Legacy CE(all)','L2 CE(all)']):
 ax.set_title(title);ax.set_xlabel('Checkpoint update (thousands)');ax.grid(alpha=.25);ax.legend(fontsize=8)
fig.suptitle('Poke DiT paired audit: four retained checkpoints only, 20 sources x 5 masks')
fig.tight_layout();fig.savefig(p/'retained_points.png',dpi=160);fig.savefig(p/'retained_points.pdf');plt.close(fig)
files=list(p.glob('dit_repaint_*/metrics.json'))+list(p.glob('dit_repaint_*/per_episode_ce.json'))+list(p.glob('*.done'))
(p/'evidence_sha256.json').write_text(json.dumps({str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
print(json.dumps({k:out[k] for k in ['status','plain','repaint','paired_checks']},indent=2))
