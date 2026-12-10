"""Lossless projection of shared RGB-D episodes for the disk-limited 4070."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    paths = sorted(a.data.glob('*.h5'))
    assert len(paths) == 100
    assert json.loads((a.data/'REPLAY_GATE.json').read_text())['success']
    assert json.loads((a.data/'DATA_DONE.json').read_text())['successful_demos'] == 100
    a.output.mkdir(parents=True, exist_ok=True)
    records = []
    for source in paths:
        target = a.output/source.name
        tmp = target.with_suffix('.tmp')
        fields = {}
        with h5py.File(source) as src, h5py.File(tmp, 'w') as dst:
            for name in ('rgb', 'state', 'pose'):
                value = src[name][:]
                dst.create_dataset(name, data=value, compression='lzf')
                fields[name] = hashlib.sha256(value.tobytes()).hexdigest()
            dst.attrs.update(dict(src.attrs))
        with h5py.File(source) as src, h5py.File(tmp) as dst:
            for name in fields:
                assert src[name].dtype == dst[name].dtype
                assert np.array_equal(src[name][:], dst[name][:])
            assert dict(src.attrs) == dict(dst.attrs)
        tmp.replace(target)
        records.append(dict(file=source.name, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                            projected_sha256=hashlib.sha256(target.read_bytes()).hexdigest(), fields=fields))
    for name in ('REPLAY_GATE.json', 'DATA_DONE.json', 'collection.jsonl'):
        (a.output/name).write_bytes((a.data/name).read_bytes())
    (a.output/'PROJECTION.json').write_text(json.dumps(dict(source=str(a.data),
        semantics='Exact same RGB/state/pose arrays, dtypes, attributes and episodes; unused RGB-D fields omitted',
        records=records), indent=2))
    print(json.dumps(dict(episodes=len(records), bytes=sum(p.stat().st_size for p in a.output.glob('*.h5')))))


if __name__ == '__main__':
    main()
