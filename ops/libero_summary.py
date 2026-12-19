"""Summarize fixed-50 histories and retained-weight 100-episode audits separately."""
import json
import math
from pathlib import Path
from statistics import mean

out = Path('/grogu/user/buh/outputs/rose-paper-dec10')
targets = {'dp': (60.00,None), 'dit':(59.67,None), 'stc':(50.67,.060),
           'ip_refmix':(64.67,.045)}
def rank(rows, paired):
    values = []
    for step, report in sorted(rows.items()):
        overall = (report['paired_repaint'] if paired else report)['overall']
        sr, ce = overall['pc_success'],overall['ce_l2_all']
        assert 0<=sr<=100 and math.isfinite(ce) and ce>=0
        values.append(dict(step=step,sr_pct=sr,ce_all_l2=ce))
    assert len(values)>=3
    sr_best = sorted(values,key=lambda r:(-r['sr_pct'],r['step']))[:3]
    ce_best = sorted(values,key=lambda r:(r['ce_all_l2'],r['step']))[:3]
    return dict(top3_sr_pct=mean(r['sr_pct'] for r in sr_best),top3_sr_points=sr_best,
                lowest3_ce_l2=mean(r['ce_all_l2'] for r in ce_best),lowest3_ce_points=ce_best)

def measured_ce_summary(entry, original, audited):
    points=entry['lowest_three']['measured_ce']
    declared=entry['lowest_three']['declared_ce']
    assert len(points)==len(declared)==3
    assert [p['step'] for p in declared]==[p['step'] for p in original['lowest3_ce_points']]
    assert math.isclose(mean(p['value'] for p in declared),original['lowest3_ce_l2'],rel_tol=1e-6,abs_tol=1e-8)
    return dict(lowest3_ce_l2=mean(p['value'] for p in points),points=points,
                points_with_retained100=[p['step'] for p in points if p['step'] in audited])

def main():
    summary = {}
    for method,(sr,ce) in targets.items():
        run=out/method
        assert (out/(method+'.done')).is_file()
        journal=[json.loads(line) for line in (run/'logs/eval_metrics.jsonl').read_text().splitlines()]
        history={row['step']:row['metrics'] for row in journal}
        assert len(history)==len(journal)
        audited={int(p.stem):json.loads(p.read_text()) for p in (run/'audit100').glob('*.json')}
        normalization=json.loads((run/'ce_normalization.json').read_text())
        for paired in ([False] if method=='stc' else [False,True]):
            main50, audit100 = rank(history,paired),rank(audited,paired)
            selected={r['step'] for key in ('top3_sr_points','lowest3_ce_points') for r in main50[key]}
            assert selected <= audited.keys(), (method,selected-audited.keys())
            if method=='ip_refmix':
                assert 125000 in audited
            label=method+('_repaint' if paired else '')
            # The source policy for the published RePaint row is ambiguous.
            paper=(51.33,.026) if paired and method in ('dp','dit') else (None,None) if paired else (sr,ce)
            summary[label]=dict(training50=main50,retained100=audit100,paper_sr_pct=paper[0],paper_ce=paper[1])
            mode='repaint' if paired else 'plain'
            measured={scope:measured_ce_summary(normalization[scope][mode],original,audited)
                      for scope,original in [('fixed50',main50),('retained100',audit100)]}
            summary[label]['training_frame_minmax_ce']=measured
            summary[label]['normalization_note']=normalization['note']
            if paper[0] is not None:
                delta=main50['top3_sr_pct']-paper[0]
                summary[label].update(sr_delta_pp=delta,review_sr=abs(delta)>3)
            if paper[1] is not None:
                summary[label]['ce_delta']=main50['lowest3_ce_l2']-paper[1]
    path=out/'libero_summary.next'
    path.write_text(json.dumps(dict(methods=summary,ip125k_audit='ip_refmix/audit100/125000.json',
        scope='IP stage 2 is reported separately from random-mask pretraining. DP and DiT paired scores are distinct comparisons with the single published RePaint row.'),allow_nan=False,indent=2))
    path.replace(out/'libero_summary.json')

if __name__=='__main__':
    main()
