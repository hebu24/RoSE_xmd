"""One-time audit of early gate-test runs; preserve every file."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for task in ('close_box','reach_and_drag','slide_block_to_target'):
    work=ROOT/'outputs/hamster_colosseum/tasks'/task
    policy=work/'policy'
    if not (policy/'config.json').exists():continue
    cfg=json.loads((policy/'config.json').read_text())
    if cfg['demos']>=100:raise RuntimeError('Refusing to archive a full-data run')
    archive=work/'invalid_partial_data_gate_run'
    if archive.exists():raise FileExistsError(archive)
    policy.rename(archive)
    (archive/'EXCLUDED.json').write_text(json.dumps(dict(reason='Gate smoke wrote successful_demos<100 marker; premature launch. Excluded from all reported results. Fixed explicit count validation and trainer min-demos=100.',demos=cfg['demos']),indent=2))
    log=work/'train.log'
    if log.exists():log.rename(archive/'train.log')
    print(str(archive))
