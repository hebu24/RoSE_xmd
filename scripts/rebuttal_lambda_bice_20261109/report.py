"""Audit replay-derived BiCE; supplement only the clean-reference lambda table."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
TASKS=['PickCube-v1','LiftPegUpright-v1','PokeCube-v1']
LAMBDAS=[0,.25,.5,.75,1]


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--update-docs',action='store_true');a=p.parse_args()
    out=ROOT/'outputs/rebuttal_lambda_bice_20261109'
    old=ROOT/'outputs/rebuttal_lambda_20261108'
    original_summary=json.loads((old/'summary.json').read_text())
    original_rows={(r['task'],r['strength']):r for r in original_summary['rows'] if r['condition']=='clean'}
    rows=[];audits=[];max_metric_error=0.
    for task in TASKS:
        replay_manifest=json.loads((out/task/'manifest.json').read_text())
        problem2_manifest=json.loads((ROOT/'outputs/rebuttal_bice_20261108'/(task+'_ip')/'manifest.json').read_text())
        assert replay_manifest['stpm_sha256']==problem2_manifest['stpm_sha256']
        seed_order=None
        for strength in LAMBDAS:
            name=f'clean_lambda_{strength:.2f}';directory=out/task/name
            summary=json.loads((directory/'summary.json').read_text())
            assert digest(old/task/(name+'.json'))==summary['original_summary_sha256']
            episodes=sorted(json.loads((directory/'episodes.json').read_text()),key=lambda e:e['source_id'])
            assert len(episodes)==50 and len({e['source_id'] for e in episodes})==50
            keys=[(e['source_id'],e['reset_seed']) for e in episodes]
            if seed_order is None:seed_order=keys
            assert keys==seed_order
            for e in episodes:
                original=old/task/name/f'source_{e["source_id"]}.npz'
                assert digest(original)==e['original_trace_sha256']
                with np.load(directory/f'source_{e["source_id"]}.npz') as trace,np.load(original) as original_trace:
                    for k in original_trace.files:assert np.array_equal(trace[k],original_trace[k])
                    actions=trace['actions_norm'].astype(np.float64)
                    reference=trace['reference'].astype(np.float64);mask=trace['mask'];q=trace['progress'].astype(np.float64)
                    assert q.shape==(len(actions),) and np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
                    visible=np.flatnonzero(mask[:,:7].any(axis=1));target=reference[visible,-1]
                    assert np.all(mask[visible,:3]==1) and not mask[:,3:7].any()
                    distances=np.sqrt(np.mean(((actions[:,None,:3]-reference[None,visible,:3])/2)**2,axis=2))
                    spatial_match=distances.argmin(axis=0);progress_match=np.abs(q[:,None]-target[None,:]).argmin(axis=0)
                    ep=float(np.abs(q[spatial_match]-target).mean())
                    es=float(distances[progress_match,np.arange(len(visible))].mean())
                    ce=float((distances.min(axis=0)*2*np.sqrt(3)).mean())
                    for key,value in [('progress_error',ep),('spatial_error',es),('bice',ep+es),('ce_l2',ce)]:
                        delta=abs(e[key]-value);max_metric_error=max(max_metric_error,delta);assert delta<1e-10,(key,delta)
            base=original_rows[(task,strength)]
            assert abs(summary['ce_l2']-base['ce'])<1e-6 and summary['success_once']==base['sr']
            row=dict(task=task,strength=strength,condition='clean',episodes=50,successes=base['successes'],sr=base['sr'],ce=base['ce'])
            rng=np.random.default_rng(20261109);resample=rng.integers(0,50,(5000,50))
            for key in ['bice','progress_error','spatial_error']:
                values=np.array([e[key] for e in episodes]);row[key]=float(values.mean())
                assert abs(row[key]-summary[key])<1e-12
                row[key+'_ci95']=np.quantile(values[resample].mean(axis=1),[.025,.975]).tolist()
            row['replay_success_mismatches']=summary['replay_success_mismatches']
            row['replay_end_mismatches']=summary['replay_end_mismatches']
            assert len(summary['parity_checks'])==2
            audits+=summary['parity_checks'];rows.append(row)
    mismatch=sum(len(r['replay_success_mismatches']) for r in rows)
    end_mismatch=sum(len(r['replay_end_mismatches']) for r in rows)
    results=dict(episodes=750,groups=15,condition='clean',progress_source='Original actions replayed from original seeds; causal pre-action STPM at each step',
                 original_sr_ce_retained=True,same_stpm_as_problem2=True,rows=rows,replay_success_mismatches=mismatch,replay_end_mismatches=end_mismatch,
                 independent_metric_max_abs_error=max_metric_error,stpm_native_parity_max_abs_error=max(x['max_abs_error'] for x in audits))
    (out/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    with (out/'results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lookup={(r['task'],r['strength']):r for r in rows}
    table=['| λ | PickCube SR | CE | BiCE ↓ | LiftPegUpright SR | CE | BiCE ↓ | PokeCube SR | CE | BiCE ↓ | 三任务平均 SR | 平均 CE | 平均 BiCE ↓ |',
           '|'+ '|'.join(['---:']*13)+'|']
    for strength in LAMBDAS:
        selected=[lookup[(t,strength)] for t in TASKS];cells=[f'{strength:g}']
        for r in selected:cells += [f'{r["sr"]:.0%}（{r["successes"]}/50）',f'{r["ce"]:.5f}',f'{r["bice"]:.5f}']
        cells += [f'{np.mean([r["sr"] for r in selected]):.2%}',f'{np.mean([r["ce"] for r in selected]):.5f}',f'{np.mean([r["bice"] for r in selected]):.5f}']
        table.append('| '+' | '.join(cells)+' |')
    table='\n'.join(table)
    (out/'clean_table.md').write_text(table+'\n')
    note=('BiCE按Problem2定义补算：旧记录未保存逐步progress，故从原初态回放已保存动作，用同一STPM重建执行前progress；'
          'SR和CE沿用原值。'+f'回放与原记录的 success_once 一致{750-mismatch}/750条，success_at_end 一致{750-end_mismatch}/750条。'
          '两项分量及95%区间见补算记录。')
    (out/'README.md').write_text('无噪声 λ 实验 BiCE 补算（2026-11-09）\n\n'+note+'\n\n'+table+'\n\n[逐组与核验记录](summary.json)；[CSV](results.csv)。\n')
    if a.update_docs:
        targets=[(ROOT/'docs/Rebuttal.md','../outputs/rebuttal_lambda_bice_20261109/summary.json'),
                 (old/'result_table.md','../rebuttal_lambda_bice_20261109/summary.json')]
        for path,link in targets:
            text=path.read_text();anchor=text.index('## Problem3:') if path.name=='Rebuttal.md' else 0
            start=text.index('**无额外噪声**',anchor);stop=text.index('**参考 progress 噪声 σ=0.10**',start)
            replacement='**无额外噪声**\n\n'+table+'\n\n'+note+f' [BiCE补算记录]({link})。\n\n'
            path.write_text(text[:start]+replacement+text[stop:])
        # Supplement the existing machine-readable report, leaving noisy rows unchanged.
        for row in original_summary['rows']:
            if row['condition']=='clean':
                added=lookup[(row['task'],row['strength'])]
                for k in ['bice','progress_error','spatial_error','bice_ci95','progress_error_ci95','spatial_error_ci95']:
                    row[k]=added[k]
        original_summary['clean_bice_supplement']=dict(path='../rebuttal_lambda_bice_20261109/summary.json',progress_source=results['progress_source'])
        (old/'summary.json').write_text(json.dumps(original_summary,indent=2,allow_nan=False))
        with (old/'results.csv').open() as f:
            reader=csv.DictReader(f);fields=reader.fieldnames;csv_rows=list(reader)
        added_fields=['bice','progress_error','spatial_error','bice_ci95','progress_error_ci95','spatial_error_ci95']
        fields=fields+[k for k in added_fields if k not in fields]
        for row in csv_rows:
            if row['condition']=='clean':
                extra=lookup[(row['task'],float(row['strength']))]
                row.update({k:extra[k] for k in added_fields})
        with (old/'results.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(csv_rows)
    print(json.dumps({k:v for k,v in results.items() if k!='rows'}))


if __name__=='__main__':main()
