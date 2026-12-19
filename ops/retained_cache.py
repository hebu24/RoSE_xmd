"""Reuse complete fixed-100 audits only for a final retained, byte-identical candidate."""
import hashlib
import json
from pathlib import Path

ops=Path('/home/buh/rose-paper-dec10/ops')
root=ops.parent
out=Path('/grogu/user/buh/outputs/rose-paper-dec10')
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def frozen_input_matches(path, expected):
    if path.exists():
        return sha(path) == expected
    finals = {out / f'stpm_task{i}/checkpoints/reward_final.pt' for i in range(10)}
    if path not in finals or path.is_symlink():
        return False
    receipt = out / 'inspection-20261217T0300/offsite-files.json'
    if sha(receipt) != '4b3ea3e64c58800312f18daf654024630bfea8189c7c3c8824d466998f7991bc':
        return False
    archived = json.loads(receipt.read_text())[str(path.relative_to(out))]
    return archived['sha256'] == expected and archived['bytes'] > 0

def _find_audit(checkpoint, method):
    index=out/'retained-cache'/method/(checkpoint.name+'.json')
    if not index.is_file():
        return None
    read=lambda p:json.loads(p.read_text())
    entry=read(index)
    proof=Path(entry['verified'])
    assert proof.resolve().is_relative_to(out) and sha(proof)==entry['verified_sha256']
    record=read(proof)
    assert record['method']==method and record['step']==int(checkpoint.name)
    expected_sources={'evaluate.py':root/'scripts/libero_paper_suite_20261104/evaluate.py',
                      'paper_eval.py':root/'scripts/libero_paper_suite_20261104/paper_eval.py',
                      'official_eval_identity.json':ops/'official_eval_identity.json'}
    model=checkpoint/'pretrained_model'
    files={p.name:sha(p) for p in model.iterdir() if p.is_file()}
    if files!=record['hashes'] or {k:sha(p) for k,p in expected_sources.items()}!=record['evaluator']:
        print('The cached candidate or evaluator differs. Running the full retained audit.',flush=True)
        return None
    if any(not frozen_input_matches(Path(path), h) for path,h in entry['inputs'].items()):
        print('A retained-evaluation input changed. Running the full retained audit.',flush=True)
        return None
    # Confirm that the same official dataset, assets and frozen encoder are still on disk.
    manifest=ops/'libero.sha256'
    data=Path('/grogu/user/buh/data/rose-paper-dec10')
    for line in manifest.read_text().splitlines():
        expected,name=line.split('  ',1)
        if sha(data/name)!=expected:
            print('A source differs from the retained-evaluation manifest.',flush=True)
            return None
    result=proof.parent/'report.json'
    assert sha(result)==record['report_sha256']
    report=read(result)
    modes = [('plain', report)]
    if method == 'stc':
        assert 'paired_repaint' not in report and set(record['modes']) == {'plain'}
    else:
        modes.append(('repaint', report['paired_repaint']))
    for mode,part in modes:
        assert len(part['per_episode'])==record['modes'][mode]['episodes']==100
        assert sha(Path(part['trace_path']))==record['modes'][mode]['trace_sha256']
    return result

def find_audit(checkpoint, method):
    try:
        return _find_audit(checkpoint,method)
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"Retained cache failed verification for {checkpoint.name}: {type(error).__name__}. Running the official evaluator.",flush=True)
        return None
