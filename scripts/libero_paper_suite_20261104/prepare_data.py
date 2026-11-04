"""Materialize reference-mask variants while hard-linking immutable videos."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


SPECS = [('points', 1.0), ('3D_points', 1.0), ('3D_points', .2),
         ('pose_motion_planning', .2), ('mix0', None)]


def mask_for(length, slot, seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros((length, 7), np.float32)
    if slot == 0:
        mask[:, :2] = 1
    elif slot == 1:
        mask[:, :3] = 1
    elif slot in [2, 3]:
        indices = rng.choice(length, max(1, int(length * .2)), replace=False)
        mask[indices, :3 if slot == 2 else 7] = 1
    else:
        mask[:, :2] = 1
        indices = rng.choice(length, min(4, length), replace=False)
        mask[indices[0]] = 1
        mask[indices[1:], :3] = 1
    return mask


def prepare(source, target, evaluation):
    marker = target / 'PREPARED.json'
    if marker.exists():
        return json.loads(marker.read_text())
    if target.exists():
        raise FileExistsError('Incomplete output; inspect before retry: ' + str(target))
    shutil.copytree(source, target, copy_function=os.link, ignore=shutil.ignore_patterns('.cache'))
    metadata_paths = sorted((target / 'meta/episodes').rglob('*.parquet'))
    records = [row for p in metadata_paths for row in pq.read_table(p).to_pylist()]
    by_task = defaultdict(list)
    for row in records:
        by_task[int(row['libero/task_id'])].append(row)
    assert set(by_task) == set(range(10))
    selected, assignment, initial_states, lengths = [], {}, {}, {}
    for task, rows in sorted(by_task.items()):
        rows.sort(key=lambda x: int(x['episode_index']))
        assert len(rows) == (10 if evaluation else 50), (task, len(rows))
        for offset, row in enumerate(rows):
            ep = int(row['episode_index'])
            lengths[ep] = int(row['length'])
            assignment[ep] = offset % (5 if evaluation else 4)
            assert row.get('libero/init_state') is not None
            state = np.asarray(row['libero/init_state'], dtype=np.float64)
            initial_states[str(ep)] = hashlib.sha256(state.tobytes()).hexdigest()
            if evaluation and offset < 5:
                selected.append(ep)
    # Write new parquet inodes; never modify a hard-linked source file in place.
    for path in sorted((target / 'data').rglob('*.parquet')):
        table = pq.read_table(path)
        episodes = np.asarray(table['episode_index'])
        frames = np.asarray(table['frame_index'])
        masks = np.zeros((len(table), 7), np.float32)
        for ep in np.unique(episodes):
            indices = np.flatnonzero(episodes == ep)
            masks[indices] = mask_for(lengths[int(ep)], assignment[int(ep)], 42 + int(ep))[frames[indices]]
        name = 'mam.mas_action_mask'
        column = table.schema.field(name)
        table = table.set_column(table.schema.get_field_index(name), column,
                                 pa.array(masks.tolist(), type=column.type))
        temp = path.with_suffix('.pending')
        pq.write_table(table, temp); temp.replace(path)
    for path in metadata_paths:
        table = pq.read_table(path)
        rows = table.to_pylist()
        for row in rows:
            slot = assignment[int(row['episode_index'])]
            row['mask_type'], row['mask_type_slot'] = SPECS[slot][0], slot
        temp = path.with_suffix('.pending')
        pq.write_table(pa.Table.from_pylist(rows), temp); temp.replace(path)
    manifest_path = target / 'meta/libero_pipeline.json'
    manifest = json.loads(manifest_path.read_text())
    manifest.update(mask_types=[s[0] for s in SPECS[:5 if evaluation else 4]],
                    mask_assign_mode='balanced_per_task_per_episode',
                    mask_specs=[{'mask_type': name, 'retain_ratio': ratio, 'mask_type_slot': slot}
                                for slot, (name, ratio) in enumerate(SPECS[:5 if evaluation else 4])],
                    reproduction_source=str(source), reproduction_seed=42)
    temp = manifest_path.with_suffix('.pending');temp.write_text(json.dumps(manifest, indent=2));temp.replace(manifest_path)
    result = {'source': str(source), 'target': str(target), 'source_episodes': len(records),
              'selected_eval_episodes': sorted(selected), 'mask_assignment': assignment,
              'initial_state_sha256': initial_states,
              'notes': ['Fixed downloaded data revision; historical refmix files unavailable.',
                        'Videos share source inodes; masks/episode metadata are independent files.',
                        'One mask per source, balanced within each task; no Mix0 in training.',
                        'Eval container has100 sources; primary guide protocol selects5 per task=50.']}
    marker.write_text(json.dumps(result, indent=2));return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);a=p.parse_args()
    base=a.data.resolve()
    train=prepare(base/'source/libero10_500_train',base/'refmix_train',False)
    test=prepare(base/'source/libero10_100_eval_official',base/'refmix_eval',True)
    train_states=set(train['initial_state_sha256'].values())
    overlap=[e for e in test['selected_eval_episodes'] if test['initial_state_sha256'][str(e)] in train_states]
    audit={'train_sources':500,'primary_eval_sources':50,'raw_initial_state_overlap':overlap,
           'eval_episodes':test['selected_eval_episodes']}
    (base/'split_audit.json').write_text(json.dumps(audit,indent=2))
    if overlap:raise RuntimeError('Train/eval initial-state overlap: '+str(overlap))
    print(json.dumps(audit))


if __name__=='__main__':main()
