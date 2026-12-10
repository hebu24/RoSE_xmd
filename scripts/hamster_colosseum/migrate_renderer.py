"""Preserve software-rendered pilot collection; start uniform NVIDIA datasets."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/hamster_colosseum'
rows=[]
for task in ['close_box','open_drawer','close_laptop_lid','slide_block_to_target','basketball_in_hoop','reach_and_drag']:
    root=BASE/'data'/task
    old=root/'train'
    if old.exists():
        dest=root/'train_cpu_renderer_archived'
        if dest.exists():raise FileExistsError(dest)
        count=len(list(old.glob('*.h5')));old.rename(dest)
        rows.append(dict(task=task,archived=str(dest),demos=count))
    work=BASE/'tasks'/task
    for name in ('DATA_READY.json','TRAIN_READY.json','replay.json'):
        path=work/name
        if path.exists():path.rename(work/('cpu_renderer_'+name))
(BASE/'renderer_migration.json').write_text(json.dumps(dict(reason='Uniform NVIDIA renderer, measured ~6x faster than Xvfb llvmpipe; preserve all prior data.',datasets=rows),indent=2))
print(json.dumps(rows))
