"""Raw DiT data with the same source split as the corresponding MAM/STC run."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py

p = argparse.ArgumentParser()
p.add_argument('--mam-work', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
manifest = json.loads((a.mam_work/'data/manifest.json').read_text())
source = Path(manifest['source'])
meta = json.loads(source.with_suffix('.json').read_text())
episodes = {int(x['episode_id']): x for x in meta['episodes']}
a.output.mkdir(parents=True, exist_ok=False)
assert set(manifest['source_ids']['train']).isdisjoint(manifest['source_ids']['eval'])
assert set(manifest['source_seeds']['train']).isdisjoint(manifest['source_seeds']['eval'])
with h5py.File(source) as src:
    for split, expected in [('train', 500), ('eval', 100)]:
        ids = manifest['source_ids'][split]
        assert len(ids) == expected
        with h5py.File(a.output/f'{split}.h5', 'x') as dst:
            for k, v in src.attrs.items():
                dst.attrs[k] = v
            for j, i in enumerate(ids):
                assert src[f'traj_{i}/success'][()].any()
                src.copy(f'traj_{i}', dst, name=f'traj_{j}')
        out = {k: v for k, v in meta.items() if k != 'episodes'}
        out['episodes'] = [dict(episodes[i], episode_id=j, source_episode_id=i) for j, i in enumerate(ids)]
        (a.output/f'{split}.json').write_text(json.dumps(out, indent=2))
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()
(a.output/'manifest.json').write_text(json.dumps({
    'source_mam_manifest': str((a.mam_work/'data/manifest.json').resolve()),
    'source_ids': manifest['source_ids'], 'source_seeds': manifest['source_seeds'],
    'normalization': 'Raw state/actions; DiT fits action normalization on its 500 training demonstrations only.',
    'sha256': {f.name: digest(f) for f in a.output.glob('*.h5')}
}, indent=2))
print('Validated raw train500/eval100 with MAM source IDs and seeds', flush=True)
