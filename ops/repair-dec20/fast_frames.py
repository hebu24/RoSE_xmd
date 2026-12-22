"""Cache deterministic LIBERO frame tensors and native episode-clamped windows on the allocated node."""

import os
from pathlib import Path

import numpy as np
import torch


def cache_frames(dataset):
    if os.environ.get("ROSE_CACHE_FRAMES") != "1":
        return dataset
    reader = dataset.reader
    assert not reader._meta.video_keys and reader._image_transforms is None
    hf = dataset.hf_dataset
    n = len(hf)
    images = set(reader._meta.camera_keys)
    dest = Path(os.environ["TMPDIR"]) / "frame-arrays"
    dest.mkdir(exist_ok=True)
    marker = dest / "ready"
    if not marker.exists():
        arrays = {}
        for first in range(0, n, 128):
            batch = hf[first : min(first + 128, n)]
            for key, values in batch.items():
                v = torch.stack(values)
                if key in images:
                    packed = v.mul(255).round().to(torch.uint8)
                    assert torch.equal(v, packed.float().div_(255))
                    v = packed
                a = v.numpy()
                if key not in arrays:
                    arrays[key] = np.lib.format.open_memmap(
                        dest / (key + ".npy"),
                        mode="w+",
                        dtype=a.dtype,
                        shape=(n, *a.shape[1:]),
                    )
                arrays[key][first : first + len(a)] = a
        for arr in arrays.values():
            arr.flush()
        marker.write_text(str(n))
    assert int(marker.read_text()) == n
    # Private mmap views share the clean page cache across DataLoader processes.
    arrays = {
        p.stem: torch.from_numpy(np.load(p, mmap_mode="c")) for p in dest.glob("*.npy")
    }
    assert torch.equal(arrays["index"].reshape(-1), torch.arange(n))
    episodes = arrays["episode_index"].reshape(-1).numpy()
    tasks = arrays["task_index"].reshape(-1).numpy()
    starts = np.flatnonzero(np.r_[True, episodes[1:] != episodes[:-1]])
    ends = np.r_[starts[1:], n]
    firsts = np.repeat(starts, ends - starts)
    lasts = np.repeat(ends - 1, ends - starts)
    labels = {}
    for s, e in zip(starts, ends):
        ep = int(episodes[s])
        meta = reader._meta.episodes[ep]
        assert (meta["dataset_from_index"], meta["dataset_to_index"]) == (s, e)
        assert np.all(tasks[s:e] == tasks[s])
        labels[ep] = reader._resolve_task_description(int(tasks[s]), ep)
    keys = reader.delta_indices or {}
    windows = {}
    for deltas in {tuple(v) for v in keys.values()}:
        index = np.arange(n)[:, None] + np.array(deltas)[None, :]
        windows[deltas] = (
            torch.from_numpy(np.clip(index, firsts[:, None], lasts[:, None])),
            torch.from_numpy((index < firsts[:, None]) | (index > lasts[:, None])),
        )
    use = {key: windows[tuple(val)] for key, val in keys.items()}

    def get_item(idx):
        result = {key: arr[idx] for key, arr in arrays.items() if key not in use}
        for key, (ids, pad) in use.items():
            result[key] = arrays[key].index_select(0, ids[idx])
            result[key + "_is_pad"] = pad[idx]
        for key in images:
            result[key] = result[key].float().div_(255)
        result["task"] = labels[int(episodes[idx])]
        return result

    # Native element-by-element checks cover interiors and both sides of episode boundaries.
    sample = np.unique(
        np.r_[
            starts[::37],
            ends[::37] - 1,
            np.random.default_rng(617).integers(n, size=64),
        ]
    )
    for i in sample:
        original = reader.get_item(int(i))
        cached = get_item(int(i))
        assert cached.keys() == original.keys()
        for key, value in original.items():
            actual = cached[key]
            if isinstance(value, torch.Tensor):
                assert value.dtype == actual.dtype and torch.equal(value, actual), (
                    i,
                    key,
                )
            else:
                assert value == actual, (i, key)
    reader.get_item = get_item
    print(
        f"Verified native frame cache for {n} frames, {len(sample)} reference samples",
        flush=True,
    )
    return dataset
