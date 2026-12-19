"""Compare Figure 5 SR at fixed benchmark weights while retaining each suite's own Top-3."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

out = Path('/grogu/user/buh/outputs/rose-paper-dec10')
ops = Path('/home/buh/rose-paper-dec10/ops')
sys.path.insert(0,str(ops))
from fig5 import groups, paper_sr_pct, tasks

def read(path):
    return json.loads(path.read_text())

def weighted(groups_pct):
    assert set(groups_pct)==set(groups)
    assert all(0<=v<=100 for v in groups_pct.values())
    return mean(groups_pct[g] for g,slots in groups.items() for _ in slots)

def mix(ms,lib,lib_fraction):
    result = {g:(1-lib_fraction)*ms[g]+lib_fraction*lib[g] for g in groups}
    result['Average'] = weighted(result)
    return result

def publish(path, data):
    draft = path.with_suffix('.next')
    draft.write_text(json.dumps(data,indent=2,allow_nan=False))
    draft.replace(path)

def file_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check_reference():
    means={'stc':(76.67,50.67),'ip':(92.67,64.67),'repaint':(80.04,51.33)}
    result={}
    for method,(ms,lib) in means.items():
        bars=paper_sr_pct[method]
        recovered=weighted({k:bars[k] for k in groups})
        assert abs(recovered-bars['Average'])<=.01
        result[method]=dict(printed_average=bars['Average'],five_slot_mean=recovered,
                            table1_equal_suite=mean([ms,lib]),difference_pp=mean([ms,lib])-bars['Average'])
    return result

def verify_existing(visit):
    data=read(visit/'fig5-ip-latest.json')
    for r in data['mean']:
        group_pct={g:100*v for g,v in r['groups'].items()}
        assert math.isclose(weighted(group_pct),100*r['sr'],abs_tol=1e-6)
        for t in tasks:
            one=data['tasks'][t][str(r['step'])]
            assert math.isclose(weighted({g:100*v for g,v in one['groups'].items()}),100*one['success_once'],abs_tol=1e-6)
    # Each endpoint and the midpoint must reproduce independent arithmetic on the printed groups.
    ms={g:paper_sr_pct['stc'][g] for g in groups}
    lib={g:paper_sr_pct['ip'][g] for g in groups}
    assert math.isclose(mix(ms,lib,.5)['Average'],(weighted(ms)+weighted(lib))/2)
    assert all(mix(ms,lib,0)[g]==ms[g] and mix(ms,lib,1)[g]==lib[g] for g in groups)
    publish(visit/'fig5-suites-check.json',dict(reference=check_reference(),actual_ms_rounds=len(data['mean']),
        curve_sha256=file_sha(visit/'fig5-ip-latest.json'),mode='formula validation only'))

def main():
    paths=[out/'fig5.json',out/'table1_maniskill.json',out/'libero_fig5.json',out/'libero_summary.json']
    ms, ms_table, lib, lib_table = map(read, paths)
    result={}
    for mani,libero in [('stc','stc'),('ip','ip_refmix'),('repaint','dp_repaint'),('repaint','dit_repaint')]:
        m=ms['summary'][mani]
        l=lib['methods'][libero]
        mt=ms_table[mani]
        lt=lib_table['methods'][libero]['training50']
        ms_pct={g:m['sr_pct'][g] for g in groups}
        lib_pct=l['group_sr_pct']
        assert set(m['top3_sr_steps'])==set(tasks)
        assert all(m['top3_sr_steps'][t]==mt['by_task'][t]['sr_steps'] for t in tasks)
        assert l['steps']==[r['step'] for r in lt['top3_sr_points']]
        assert math.isclose(weighted(ms_pct),mt['sr_pct'],abs_tol=1e-5)
        assert math.isclose(weighted(lib_pct),lt['top3_sr_pct'],abs_tol=1e-5)
        combined=mix(ms_pct,lib_pct,.5)
        result[libero]=dict(mani_method=mani,libero_method=libero,maniskill_sr=ms_pct,libero_sr=lib_pct,
            equal_suite_sr_pct=combined,difference_from_figure_pp={g:combined[g]-paper_sr_pct[mani][g] for g in combined},
            ms_selected=m['top3_sr_steps'],lib_selected=l['steps'])
    publish(out/'fig5_suite_comparison.json',dict(scope='SR sensitivity at equal suite weights, a published-weight hypothesis. The two baseline RePaint choices are separate. For CE use the native per-suite curves.',
        formula_check=check_reference(),inputs={p.name:file_sha(p) for p in paths},rows=result))

if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        verify_existing(out/'inspection-20261212T1200')
    else:
        assert len(sys.argv)==1
        main()
