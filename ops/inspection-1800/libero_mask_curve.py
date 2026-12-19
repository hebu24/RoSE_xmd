"""Summarize fixed-50 LIBERO reference slots from the Table 1 checkpoint selection."""
import json
import math
from pathlib import Path
from statistics import mean

out = Path('/grogu/user/buh/outputs/rose-paper-dec10')
slots = ('points', '3D_points', '3D_points', 'pose_motion_planning', 'mix0')
groups = {'3D points': (2,), '7D poses': (3,), '2D/3D flow': (0, 1), 'Mix0': (4,)}

def by_reference(report):
    episodes = report['per_episode']
    assert len(episodes) == 50 and len({e['mam_episode_index'] for e in episodes}) == 50
    table = {}
    for index, kind in enumerate(slots):
        rows = [e for e in episodes if e['mask_type_slot'] == index]
        assert sorted(e['task_id'] for e in rows) == list(range(10))
        assert all(e['mask_type'] == kind and e['success'] in (0,1) for e in rows)
        table[index] = 100 * mean(e['success'] for e in rows)
    sr = mean(table.values())
    assert math.isclose(sr, report['overall']['pc_success'], abs_tol=1e-6)
    grouped = {g: mean(table[s] for s in indices) for g, indices in groups.items()}
    return dict(overall_sr_pct=sr, slot_sr_pct=table, group_sr_pct=grouped)

def main():
    inputs = json.loads((out/'libero_summary.json').read_text())['methods']
    result = {}
    for method in ('stc', 'ip_refmix', 'dp', 'dit'):
        run = out/method
        assert (out/(method+'.done')).is_file()
        norm = json.loads((run/'ce_normalization.json').read_text())['fixed50']
        journal = [json.loads(l) for l in (run/'logs/eval_metrics.jsonl').read_text().splitlines()]
        for mode in (('plain',) if method=='stc' else ('plain','repaint')):
            label = method if mode=='plain' else method+'_repaint'
            curve = {}
            for point, ce in zip(journal, norm[mode]['curve'], strict=True):
                step = point['step']
                assert ce['step']==step and step not in curve
                report = point['metrics'] if mode=='plain' else point['metrics']['paired_repaint']
                entry = by_reference(report)
                assert math.isclose(ce['declared_ce'], report['overall']['ce_l2_all'], rel_tol=1e-6)
                entry.update(ce_metadata_range=ce['declared_ce'], ce_frame_range=ce['measured_ce'])
                curve[step] = entry
            selected = [r['step'] for r in inputs[label]['training50']['top3_sr_points']]
            assert selected == sorted(curve,key=lambda s:(-curve[s]['overall_sr_pct'],s))[:3]
            result[label] = dict(steps=selected, group_sr_pct={g:mean(curve[s]['group_sr_pct'][g] for s in selected) for g in groups},curve=curve)
    path=out/'libero_fig5.next'
    path.write_text(json.dumps(dict(scope='LIBERO-10 fixed-50. IP is the structured-mask second stage. Separate suite results; published pooling across suites is unverified.',methods=result),indent=2,allow_nan=False))
    path.replace(out/'libero_fig5.json')

if __name__=='__main__':
    main()
