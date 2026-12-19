"""Evaluate one ManiSkill DiT EMA with both protocols before training continues."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path("/home/buh/rose-paper-dec10")
suite = root / "scripts/maniskill_paper_suite_20261102"
dit = root / "scripts/dit_stc_20261102"
env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [
    suite/"source", dit/"source", suite/"dependencies", suite, dit, root/"ManiSkill"
])))
work = Path.cwd()
run = work / "runs" / sys.argv[1]
step = int(sys.argv[2])
if work.resolve().samefile("/grogu/user/buh/outputs/rose-paper-dec10/joint/LiftPegUpright-v1") and sys.argv[1] == "dit" and step >= 250000:
    os.execv(sys.executable, [sys.executable, str(root / "ops/parallel-eval-dec18/lift.py"), "enqueue", str(step)])
weight = run / "checkpoints/paired.pt"
with weight.open("rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
pair = work / "paired" / f"{step:06d}"
pair.mkdir(parents=True, exist_ok=True)
reference = None
reports = {}
for mode in ("plain", "repaint"):
    dest = pair / f"{mode}-{time.time_ns()}"
    cmd = [sys.executable, str(suite/"repaint_eval.py"), "--checkpoint", str(weight),
           "--dit-run", str(run), "--mam-work", str(work), "--output", str(dest),
           "--sources", "20"]
    if mode == "plain":
        cmd.append("--plain")
    subprocess.run(cmd, env=env, check=True)
    report = json.loads((dest/"metrics.json").read_text())
    assert report["mode"] == mode and report["episodes"] == 100
    assert len(json.loads((dest/"per_episode_ce.json").read_text())) == 100
    ids = (report["source_indices"], report["reset_seeds"], report["seed"])
    assert len(set(ids[0])) == 100 and len(ids[1]) == 100
    assert reference is None or reference == ids
    reference = ids
    reports[mode] = dest.name
receipt = pair / "paired.next"
receipt.write_text(json.dumps(dict(step=step, weight_sha256=sha, reports=reports)))
receipt.replace(pair/"paired.json")
