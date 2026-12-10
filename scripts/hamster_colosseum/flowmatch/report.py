"""Keep paper numbers, reconstructed baseline and unfinished coverage distinct."""
import json
import math
import numpy as np
import bootstrap


def read_outcomes(folder, summary):
    records=[json.loads((folder/f'{seed:06d}.json').read_text()) for seed in range(20000,20050)]
    assert all(r['seed']==seed for r,seed in zip(records,range(20000,20050)))
    assert all(r['checkpoint_sha256']==summary['checkpoint_sha256'] for r in records)
    assert sum(r['success'] for r in records)==summary['successes']
    assert summary['episodes']==50 and summary['perturbation']=='none'
    return np.asarray([int(r['success']) for r in records])


def paired(left,right):
    diff=left-right;wins=int((diff==1).sum());losses=int((diff==-1).sum());n=wins+losses
    rng=np.random.default_rng(1800)
    samples=diff[rng.integers(0,50,size=(20000,50))].mean(1)
    return dict(difference=float(diff.mean()),bootstrap95=np.quantile(samples,[.025,.975]).tolist(),
                wins=wins,losses=losses,ties=int((diff==0).sum()),bootstrap_replicates=20000,
                mcnemar_exact_two_sided_p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.)


def main():
    rows=[];comparisons=[]
    variants=['rose_random','rose_random_blank','rose_specific','rose_specific_blank','3dfa_50000','3dfa_50000_blank','3dfa_500000','3dfa_500000_blank']
    for task in ['close_box','open_drawer','close_laptop_lid','slide_block_to_target','basketball_in_hoop','reach_and_drag']:
        row={'task':task};outcomes={}
        for variant in variants:
            folder=bootstrap.BASE/'tasks'/task/'evaluation'/f'test_{variant}'
            p=folder/'summary.json'
            if not p.exists():
                completed=len(list(folder.glob('[0-9]*.json')))
                row[variant]=dict(planned=50,completed=completed,pending=50-completed,summary=None)
                continue
            summary=json.loads(p.read_text());assert summary['episodes']==50
            outcomes[variant]=read_outcomes(folder,summary)
            row[variant]=dict(planned=50,completed=50,pending=0,summary=summary)
        for left,right in [('rose_specific','3dfa_50000'),('rose_specific','3dfa_500000'),
                           ('rose_specific','rose_specific_blank'),('3dfa_50000','3dfa_50000_blank'),
                           ('3dfa_500000','3dfa_500000_blank')]:
            if left in outcomes and right in outcomes:
                comparisons.append(dict(task=task,left=left,right=right,**paired(outcomes[left],outcomes[right])))
        rows.append(row)
    value=dict(scope='Shared-data six-task reproduction; original eleven-task roster unconfirmed',
               authors_original_results=False,paper_nominal_reference=62.9,comparable_to_paper_average=False,tasks=rows,
               paired_comparisons=comparisons,comparison_scope='Descriptive matched-seed differences within each fixed task; no correction for multiple comparisons or training-seed uncertainty')
    bootstrap.BASE.mkdir(parents=True,exist_ok=True)
    (bootstrap.BASE/'report.json').write_text(json.dumps(value,indent=2))
    lines=['# Shared-data RoSE vs reconstructed 3DFA + HAMSTER','',value['scope'],
           '','All numbers below are our experiments, not author-released per-task results.','',
           '| Task | '+' | '.join(variants)+' |','|---|'+'---:|'*len(variants)]
    for row in rows:
        values=[]
        for v in variants:
            result=row[v];s=result['summary']
            if s is None:values.append(f"Pending ({result['completed']}/50 finished)")
            else:
                lo,hi=s['wilson95'];values.append(f"{s['successes']}/50; {100*s['success_rate']:.1f}% [{100*lo:.1f}, {100*hi:.1f}]")
        lines.append('| '+row['task']+' | '+' | '.join(values)+' |')
    lines+=['',value['comparison_scope']+'.']
    for c in comparisons:
        lo,hi=c['bootstrap95']
        lines+=['',f"{c['task']}: {c['left']} minus {c['right']}: {100*c['difference']:+.1f}pp; paired bootstrap95% [{100*lo:+.1f}, {100*hi:+.1f}]pp."]
    lines+=['','No eleven-task mean or superiority over the paper is claimed. The500k baseline and remaining tasks must be completed before drawing an overall conclusion.']
    (bootstrap.BASE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
