"""Aggregate only verified complete nominal test runs; retain missing coverage."""
import json
import math
from pathlib import Path
import numpy as np
from environment import TASKS,ROOT
BASE=ROOT/'outputs/hamster_colosseum'


def paired_comparison(rows, left, right):
    """Matched initial seeds, stratified bootstrap over episodes within tasks."""
    differences=[];tasks=[]
    for row in rows:
        task=row['task'];outcomes=[]
        for variant in (left,right):
            folder=BASE/'tasks'/task/'evaluation'/f'test_{variant}'
            records=[json.loads((folder/f'{seed:06d}.json').read_text()) for seed in range(20000,20050)]
            assert all(r['seed']==seed for r,seed in zip(records,range(20000,20050)))
            assert sum(r['success'] for r in records)==row[variant]['successes']
            assert all(r['checkpoint_sha256']==row[variant]['checkpoint_sha256'] for r in records)
            outcomes.append(np.array([int(r['success']) for r in records]))
        diff=outcomes[0]-outcomes[1];wins=int((diff==1).sum());losses=int((diff==-1).sum())
        n=wins+losses
        exact_p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
        tasks.append(dict(task=task,wins=wins,losses=losses,ties=int((diff==0).sum()),
                          difference=float(diff.mean()),mcnemar_exact_two_sided_p=exact_p))
        differences.append(diff)
    rng=np.random.default_rng(1300)
    samples=sum(d[rng.integers(0,len(d),size=(20000,len(d)))].mean(1) for d in differences)/len(differences)
    return dict(left=left,right=right,macro_difference=float(np.mean(differences)),
                bootstrap95=np.quantile(samples,[.025,.975]).tolist(),bootstrap_replicates=20000,
                scope='Descriptive paired comparison on these six fixed tasks; episodes resampled within each task',tasks=tasks)


def main():
    rows=[];complete=True
    for task in TASKS:
        row={'task':task}
        for variant in ('random','specific','specific_blank'):
            path=BASE/'tasks'/task/'evaluation'/f'test_{variant}'/'summary.json'
            if not path.exists():row[variant]=None;complete=False;continue
            value=json.loads(path.read_text())
            if value['episodes']!=50 or value['perturbation']!='none':raise ValueError(f'Wrong evaluation protocol: {path}')
            row[variant]=value
        rows.append(row)
    report=dict(complete=complete,tasks=rows,scope='Six-task Colosseum nominal subset, variation 0; not the full robustness benchmark')
    if complete:
        report['macro_success_rate']={v:sum(r[v]['success_rate'] for r in rows)/len(rows) for v in ('random','specific','specific_blank')}
        report['paired_comparisons']=[paired_comparison(rows,'specific','specific_blank'),paired_comparison(rows,'specific','random')]
    (BASE/'report.json').write_text(json.dumps(report,indent=2))
    lines=['# 3D HAMSTER → RoSE IP: Colosseum','',report['scope'],'',
           '| Task | Random stage | Mask-specific | No-reference ablation |','|---|---:|---:|---:|']
    for row in rows:
        values=[]
        for v in ('random','specific','specific_blank'):
            r=row[v]
            if r is None:values.append('Pending (50 planned)')
            else:
                lo,hi=r['wilson95']
                values.append(f"{r['successes']}/{r['episodes']} ({100*r['success_rate']:.1f}%; 95% CI {100*lo:.1f}–{100*hi:.1f}%)")
        lines.append('| '+row['task']+' | '+' | '.join(values)+' |')
    if not complete:lines+=['','Evaluation incomplete. No aggregate success rate is reported.']
    else:
        lines+=['','Six-task macro success: '+', '.join(f'{v} {100*s:.2f}%' for v,s in report['macro_success_rate'].items())+'.']
        for c in report['paired_comparisons']:
            lo,hi=c['bootstrap95']
            lines+=['',f"{c['left']} minus {c['right']}: {100*c['macro_difference']:+.2f} percentage points; paired within-task bootstrap95% CI [{100*lo:+.2f}, {100*hi:+.2f}]."]
        lines+=['','These fixed-task descriptive comparisons do not establish improvement over the paper or over a reconstructed3DFA baseline. Shared-data downstream comparison remains pending.']
    (BASE/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
