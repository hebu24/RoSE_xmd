"""Reproduce the verified Poke training-only preprocessing; never overwrite files."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    if a.target.exists() or a.target.with_suffix(".json").exists():
        p.error("Target exists; reuse it or choose a new path")
    meta = json.loads(a.source.with_suffix(".json").read_text())
    episodes = {e["episode_id"]: e for e in meta["episodes"]}
    records = []
    a.target.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(a.source) as source, h5py.File(a.target, "x") as target:
        for key in source:
            if not key.startswith("traj_"):
                source.copy(key, target)
                continue
            g = source[key]
            n = len(g["actions"])
            success = np.asarray(g["success"]).reshape(-1).astype(int)
            stable = np.flatnonzero(np.convolve(success, np.ones(6, dtype=int), "valid") == 6)
            end = int(stable[0]) + 6 if len(stable) else n
            assert 0 < end <= n

            def copy_group(src, dst):
                for k, v in src.attrs.items():
                    dst.attrs[k] = v
                for name, obj in src.items():
                    if isinstance(obj, h5py.Group):
                        copy_group(obj, dst.create_group(name))
                        continue
                    value = obj[:end + (obj.shape[0] == n + 1)] if obj.ndim and obj.shape[0] in (n, n + 1) else obj[()]
                    kw = {"compression": "gzip", "compression_opts": 1} if np.asarray(value).ndim and np.asarray(value).size > 256 else {}
                    d = dst.create_dataset(name, data=value, **kw)
                    for k, v in obj.attrs.items():
                        d.attrs[k] = v

            out = target.create_group(key)
            copy_group(g, out)
            assert np.array_equal(out["actions"][:], g["actions"][:end])
            assert len(out["obs/agent/qpos"]) == end + 1
            episodes[int(key[5:])]["elapsed_steps"] = end
            records.append({"trajectory": key, "source_id": int(g["source_episode_id"][()]), "original_steps": n, "trimmed_steps": end, "terminal_success": bool(success[end-1])})
    a.target.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    a.target.with_suffix(".trim_manifest.json").write_text(json.dumps({"rule": "end after first 6 consecutive success frames; no evaluation data modified", "source": str(a.source), "records": records}, indent=2))
    print("frames:", sum(x["original_steps"] for x in records), "->", sum(x["trimmed_steps"] for x in records))


if __name__ == "__main__":
    main()
