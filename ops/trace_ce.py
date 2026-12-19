"""Recompute LIBERO paper CE from persisted action sequences and visible references."""
import json
import math
from pathlib import Path
import sys
import numpy as np
ops=Path(__file__).resolve().parent
out=Path('/grogu/user/buh/outputs/rose-paper-dec10')
data=Path('/grogu/user/buh/data/rose-paper-dec10')
def check(report, stats, smoke=False, measured=None):
    path=Path(report['trace_path'])
    if smoke:
        path=ops/'ce_smoke'/path.name
    lo=np.asarray(stats['min'],dtype=np.float64)
    scale=np.maximum(np.asarray(stats['max'],dtype=np.float64)-lo,1e-8)
    entries=report['per_episode']
    results=[]
    rescored=[]
    if measured is not None:
        observed_span=np.maximum(np.asarray(measured["maximum"])-np.asarray(measured["minimum"]),1e-8)
    with np.load(path,allow_pickle=False) as trace:
        for e in entries:
            prefix=f"episode_{e['mam_episode_index']}_"
            actions=trace[prefix+'actions']
            reference=trace[prefix+'reference']
            mask=trace[prefix+'mask']>0.5
            assert mask.shape==reference.shape and mask.shape[1]==actions.shape[1]==len(scale)
            values=[]
            measured_values=[]
            for row,visible in zip(reference,mask):
                if visible.any():
                    # Translation cancels in the distance. Work independently in float64.
                    raw_delta=actions[:,visible].astype(np.float64)-row[visible]
                    delta=raw_delta*(2/scale[visible])
                    if measured is not None:
                        adjusted=raw_delta*(2/observed_span[visible])
                        measured_values.append(float(np.sqrt(np.einsum('ij,ij->i',adjusted,adjusted).min())))
                    values.append(np.sqrt(np.einsum('ij,ij->i',delta,delta).min()))
            assert len(values)==e['n_constraints'] and values
            ce=float(np.mean(values))
            assert math.isclose(ce,e['ce_l2'],rel_tol=2e-5,abs_tol=2e-6),(path,prefix,ce,e['ce_l2'])
            results.append((ce,e['success']))
            if measured is not None:
                rescored.append(dict(episode=e['mam_episode_index'],success=bool(e['success']),declared_ce=ce,measured_ce=float(np.mean(measured_values))))
    total=np.mean([ce for ce,_ in results])
    assert math.isclose(total,report['overall']['ce_l2_all'],rel_tol=2e-5,abs_tol=2e-6)
    hits=[ce for ce,success in results if success]
    if hits:
        assert math.isclose(np.mean(hits),report['overall']['ce_l2_success'],rel_tol=2e-5,abs_tol=2e-6)
    else:
        assert report['overall']['ce_l2_success'] is None
    return rescored if measured is not None else len(entries)
def verify_identity(report, expected_ids, reference):
    rows = report['per_episode']
    ids = [r['mam_episode_index'] for r in rows]
    assert len(ids) == len(expected_ids) and set(ids) == set(expected_ids), 'wrong fixed evaluation sources'
    import hashlib
    with np.load(report['trace_path'], allow_pickle=False) as trace:
        for ep in rows:
            index = ep['mam_episode_index']
            source = reference['episodes'][str(index)]
            for key in ('source_episode_id', 'task_id', 'init_state_id', 'mask_type', 'mask_type_slot'):
                assert ep[key] == source[key], (index, key)
            assert ep['diffusion_seed'] == 100000 + index, (index, 'diffusion_seed')
            prefix = f'episode_{index}_'
            target = trace[prefix+'reference']
            mask = trace[prefix+'mask']
            assert target.shape == mask.shape == (source['length'], 7) and np.isin(mask, (0, 1)).all()
            for array, dtype, key in ((target, '<f4', 'reference_sha256'), (mask, 'u1', 'mask_sha256')):
                digest = hashlib.sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()
                assert digest == source[key], (index, key)
    assert math.isclose(report['overall']['pc_success'], 100*sum(r['success'] for r in rows)/len(rows), abs_tol=1e-5)

def main():
    method=sys.argv[1]
    smoke=method=='smoke'
    base=data/('source/libero10_500_train' if method=='ip_random' else 'refmix_train')
    stats=json.loads((base/'meta/stats.json').read_text())['mam.mas_action_absolute']
    if smoke:
        rows=[json.loads(p.read_text()) for p in sorted((ops/'ce_smoke').glob('environment_smoke_*.json'))]
        assert len(rows)==3
    else:
        work=out/method
        assert (out/(method+'.done')).is_file()
        reference=json.loads((ops/'official_eval_identity.json').read_text())
        fixed=[json.loads(line)['metrics'] for line in (work/'logs/eval_metrics.jsonl').read_text().splitlines()]
        retained=[json.loads(p.read_text()) for p in sorted((work/'audit100').glob('*.json'))]
        bounds_doc=json.loads((ops/'official-source-check.json').read_text())
        assert bounds_doc['revision']==reference['revision']
        bounds=bounds_doc['training']['source/libero10_500_train' if method=='ip_random' else 'refmix_train']
        assert bounds['declared_min']==stats['min'] and bounds['declared_max']==stats['max']
        priors=[json.loads(line)['step'] for line in (work/'logs/eval_metrics.jsonl').read_text().splitlines()]
        audited=[int(path.stem) for path in sorted((work/'audit100').glob('*.json'))]
        comparison={}
        n=0
        for scope, reports, steps, ids in (('fixed50',fixed,priors,reference['primary']),('retained100',retained,audited,list(range(100)))):
            assert len(reports)==len(steps)==len(set(steps))
            curves={}
            for step,row in zip(steps,reports,strict=True):
                for name,mode in ([('plain',row)] if method=='stc' else [('plain',row),('repaint',row['paired_repaint'])]):
                    verify_identity(mode, ids, reference)
                    episodes=check(mode,stats,measured=bounds)
                    curves.setdefault(name,[]).append(dict(step=step,episodes=episodes,declared_ce=mode['overall']['ce_l2_all'],measured_ce=float(np.mean([e['measured_ce'] for e in episodes]))))
                    n+=len(episodes)
            comparison[scope]={name:dict(curve=curve,lowest_three={k:sorted([dict(step=r['step'],value=r[k]) for r in curve],key=lambda x:(x['value'],x['step']))[:3] for k in ('declared_ce','measured_ce')}) for name,curve in curves.items()}
        comparison['note']='Fixed-50 covers all protocol checkpoints. The 100-episode audit covers the weights retained by the original SR/CE rules. Both normalizations use the same saved actions and references.'
        temp=work/'ce_normalization.next'
        temp.write_text(json.dumps(comparison,allow_nan=False))
        temp.replace(work/'ce_normalization.json')
        rows=fixed+retained
    if smoke:
        n=sum(check(mode,stats,True) for row in rows for mode in ([row,row['paired_repaint']] if 'paired_repaint' in row else [row]))
    result=dict(method=method,weight_evaluations=len(rows),episode_traces=n)
    if not smoke:
        result.update(fixed_50=len(fixed), retained_100=len(retained), reference_revision=reference['revision'])
        dest=out/method/'ce_check.next'
        dest.write_text(json.dumps(result))
        dest.replace(dest.with_suffix('.json'))
    print(json.dumps(result))
if __name__=='__main__':main()
