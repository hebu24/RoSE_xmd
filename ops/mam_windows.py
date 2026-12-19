"""Index fixed numeric MAM labels in memory, using the dataset's own row transform."""
from functools import partial
import torch

LABELS = ('mam.mas_action_absolute', 'mam.mas_action_mask', 'mam.progress')

def gather_labels(original, arrays, mapping, indices):
    other = {key: rows for key, rows in indices.items() if key not in arrays}
    result = original(other)
    for key, rows in indices.items():
        if key in arrays:
            relative = rows if mapping is None else [mapping[index] for index in rows]
            result[key] = arrays[key].index_select(0, torch.tensor(relative, dtype=torch.int64))
    return result

def cache_labels(dataset):
    reader = dataset.reader
    projected = dataset.hf_dataset.select_columns(list(LABELS))
    pieces = {key: [] for key in LABELS}
    for offset in range(0, len(projected), 4096):
        batch = projected[offset:offset+4096]
        for key in LABELS:
            pieces[key].append(torch.stack(batch[key]))
    arrays = {key: torch.cat(parts) for key, parts in pieces.items()}
    for key, array in arrays.items():
        assert array.size(0) == len(dataset) and array.dtype == torch.float32
    reader._query_hf_dataset = partial(gather_labels, reader._query_hf_dataset, arrays,
                                       reader._absolute_to_relative_idx)
    return dataset
