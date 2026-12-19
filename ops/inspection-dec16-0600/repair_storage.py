from pathlib import Path
import json
out = Path('/grogu/user/buh/outputs/rose-paper-dec10')
visit = out/'inspection-20261216T0600'
# Upper bounds verified from native DiT and STC full-state sizes before admission.
full_bound = {'dit':3_500_000_000,'stc':6_400_000_000}
interval = {'dit':5000,'stc':2000}
def work(method):
    return visit/('corrected-'+method)
def additional(method):
    # Up to the first evaluation there is no previous ranked candidate. The first
    # evaluation's SR, CE and best point all select that same full checkpoint.
    ck = work(method)/'policy/checkpoints/last'
    credit = 0
    if ck.is_dir():
        try:
            last=ck.resolve(strict=True)
            if int(last.name)==json.loads((last/'training_state/training_step.json').read_text())['step']:
                credit=sum(p.stat().st_size for p in last.rglob('*') if p.is_file())
        except FileNotFoundError:
            credit=0
    return 2*full_bound[method]+150_000_000-min(full_bound[method],credit)
def admitted():
    costs = { 'repaired_'+m:additional(m) for m in interval
              if (work(m)/'reservation.json').exists() and not (work(m)/'verified.json').exists() }
    # One 0->1k worker, no rotation or ranked candidate. The subsequent 2k allocation
    # requires its own full rotation check after handoff.
    p = work('stc')/'bounded-reservation.json'
    if p.exists():
        assert 'repaired_stc' not in costs and json.loads(p.read_text())['bounded_stc_end'] == 1000
        costs['repaired_stc'] = additional('stc') - full_bound['stc']
    branch = out/'inspection-20261218T0600/corrected-dit10'
    if (branch/'reservation.json').exists() and not (branch/'verified.json').exists():
        # Two full generations and the retained 5k model may coexist before 10k.
        credit = 0
        try:
            committed = (branch/'policy/checkpoints/last').resolve(strict=True)
            if int(committed.name) == json.loads((committed/'training_state/training_step.json').read_text())['step']:
                credit = sum(p.stat().st_size for p in committed.rglob('*') if p.is_file())
        except FileNotFoundError:
            pass
        costs['repaired_dit10'] = 8_350_000_000 - min(credit, full_bound['dit'])
    return costs
