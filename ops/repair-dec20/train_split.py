"""Run the existing ManiSkill preprocessor, fitting normalization on training IDs."""
import json
from pathlib import Path
import runpy
import sys

target = Path(sys.argv[1])
ids = set(json.loads(Path(sys.argv[2]).read_text()))
assert len(ids) in (100, 500)
sys.path.insert(0, str(target.parent))
sys.path.insert(0, str(target.parent / "dependencies"))
from data_preprocess import data_preprocess_mixed as mixed


def training_keys(keys):
    subset = [key for key in keys if int(key.split("_")[-1]) in ids]
    assert len(subset) == len(ids) and len(subset) < len(keys)
    return subset


action_bounds = mixed.compute_action_min_max
state_arrays = mixed.iter_selected_state_arrays
mixed.compute_action_min_max = lambda file, keys, **kw: action_bounds(file, training_keys(keys), **kw)
mixed.iter_selected_state_arrays = lambda file, keys: state_arrays(file, training_keys(keys))
sys.argv = [str(target), *sys.argv[3:]]
print(f"Fitting action and state statistics on {len(ids)} training sources", flush=True)
runpy.run_path(str(target), run_name="__main__")
