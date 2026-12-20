"""Apply the verified 15 demonstration repairs without changing the method's masks."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path("/grogu/user/buh/data/rose-paper-dec10")
PROOF = Path("/grogu/user/buh/outputs/rose-paper-dec10/inspection-20261213T0000")
PATCHED = ("observation.state", "action", "mam.mas_action_absolute",
           "observation.images.image", "observation.images.image2")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(source, dest):
    proof = read(PROOF / "dp-corrected-short-4248737.json")
    patches = PROOF / "source-pairs-4248719"
    stats_file = PROOF / "dp-candidate-stats.json"
    assert digest(patches / "files.sha256") == proof["patch_manifest"]
    assert digest(stats_file) == proof["stats"]
    assert read(patches / "verified.json")["raw_camera_frame_matches"] == 9886
    stats = read(stats_file)
    fixes = {r["episode"]: r for r in read(patches / "result.json")["rows"]}
    assert len(fixes) == 15
    for ep, info in fixes.items():
        assert digest(patches / f"{ep}.parquet") == info["sha256"]
    shutil.copytree(source, dest, copy_function=os.symlink)
    changed = total = 0
    for path in sorted((dest / "data").rglob("*.parquet")):
        ids = pq.read_table(path, columns=["episode_index", "index", "frame_index"])
        ep = ids["episode_index"].to_numpy()
        index = ids["index"].to_numpy()
        frames = ids["frame_index"].to_numpy()
        affected = sorted(set(ep) & fixes.keys())
        total += len(ep)
        if not affected:
            continue
        table = pq.read_table(path)
        parts = [table.filter(pa.array(~np.isin(ep, affected)))]
        for i in affected:
            part = table.filter(pa.array(ep == i))
            fixed = pq.read_table(patches / f"{i}.parquet").take(pa.array(frames[ep == i]))
            assert fixed["index"].equals(part["index"])
            for name in PATCHED:
                part = part.set_column(part.schema.get_field_index(name), part.schema.field(name), fixed[name])
            parts.append(part)
            changed += len(part)
        result = pa.concat_tables(parts).sort_by([("index", "ascending")])
        assert np.array_equal(result["index"].to_numpy(), index)
        assert result["mam.mas_action_mask"].equals(table["mam.mas_action_mask"])
        temp = path.with_suffix(".partial")
        pq.write_table(result, temp)
        temp.replace(path)
    assert (changed, total) == (4958, 138090)
    path = dest / "meta/stats.json"
    values = read(path)
    values.update(stats["global_stats"])
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(values, allow_nan=False))
    tmp.replace(path)
    for path in (dest / "meta/episodes").rglob("*.parquet"):
        table = pq.read_table(path)
        rows = table.to_pylist()
        for row in rows:
            for key, values in stats["episodes"][str(row["episode_index"])].items():
                for k, v in values.items():
                    field = f"stats/{key}/{k}"
                    assert field in row
                    row[field] = v
        temp = path.with_suffix(".partial")
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), temp)
        temp.replace(path)
    print(f"Verified {changed}/{total} repaired frames, original masks, corrected training statistics", flush=True)
