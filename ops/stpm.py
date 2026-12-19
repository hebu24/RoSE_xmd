"""Run one LIBERO progress model with the reproduction protocol on a Slurm GPU."""
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pyarrow.parquet as pq
import torch

data = Path("/grogu/user/buh/data/rose-paper-dec10")
output = Path("/grogu/user/buh/outputs/rose-paper-dec10")
task = int(sys.argv[1])
name = f"stpm_task{task}"
lock = (output / f"{name}.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
done = output / f"{name}.done"
if done.exists():
    sys.exit(0)
root = data / "refmix_train"
records = [row for p in (root / "meta/episodes").rglob("*.parquet")
           for row in pq.read_table(p, columns=["episode_index", "libero/task_id"]).to_pylist()]
episodes = sorted(int(r["episode_index"]) for r in records if int(r["libero/task_id"]) == task)
assert len(records) == 500 and len(set(episodes)) == 50
attempt = output / name
attempt.mkdir(parents=True, exist_ok=True)
x = torch.ones(8, device="cuda", requires_grad=True)
x.square().sum().backward()
assert torch.all(x.grad == 2)
print(f"{name}, {torch.cuda.get_device_name()}, {len(episodes)} trajectories", flush=True)
subprocess.run([sys.executable, str(Path(__file__).with_name("train_stpm.py")),
    "--dataset.repo_id", "local/libero10_500_refmix_train", "--dataset.root", str(root),
    "--episodes", json.dumps(episodes), "--output_dir", str(attempt),
    "--n_obs_steps", "6", "--frame_gap", "2", "--d_model", "768", "--n_layers", "8",
    "--n_heads", "12", "--steps", "10000", "--batch_size", "32", "--num_workers", "2",
    "--clip_encode_batch_size", "16", "--vision_ckpt", str(data / "clip-vit-base-patch32"),
    "--require_cuda"], check=True)
for suffix in ["best", "final"]:
    ckpt = torch.load(attempt / "checkpoints" / f"reward_{suffix}.pt", weights_only=True, map_location="cpu")
    assert math.isfinite(ckpt["val_loss"])
    assert all(t.isfinite().all() for t in ckpt["model"].values() if t.is_floating_point())
assert ckpt["step"] == 10000
pending = done.with_suffix(".pending")
pending.write_text(json.dumps(dict(step=10000, best_val=ckpt["val_loss"], output=str(attempt))))
pending.replace(done)
