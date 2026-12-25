"""Move committed checkpoint trees to Takeshi, merging earlier weight archives."""
import json
import subprocess
from pathlib import Path

repo = Path(__file__).resolve().parents[3]
archive = repo / "outputs/grogu-repair-dec20-archive"
root = "/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20"
ssh = ["ssh", "-S", "/tmp/rose-dec10-%C", "grogu"]
targets = dict(ip_random=90000, ip_refmix=180000, dp=200000, dit=200000, stc=300000)

for method, target in targets.items():
    source = f"{root}/{method}/checkpoints"
    receipt = f"{root}/{method}.done.json"
    result = subprocess.run(ssh + [f"test -s {receipt} && test -d {source} && cat {receipt}"],
                            capture_output=True)
    if result.returncode == 1:
        continue
    result.check_returncode()
    if json.loads(result.stdout)["step"] != target:
        raise RuntimeError(f"Unexpected completion step for {method}")
    dest = archive / method / "checkpoints"
    dest.mkdir(parents=True, exist_ok=True)
    args = ["rsync", "-ac", "-e", "ssh -S /tmp/rose-dec10-%C"]
    paths = [f"grogu:{source}/", str(dest) + "/"]
    subprocess.run(args + paths, check=True)
    if (dest / "last").resolve(strict=True).name != f"{target:06d}":
        raise RuntimeError(f"Unexpected last checkpoint for {method}")
    for link in ("last", "best"):
        if not (dest / link / "pretrained_model/model.safetensors").is_file():
            raise RuntimeError(f"Missing {method} {link} model")
    if not (dest / "last/training_state/optimizer_state.safetensors").is_file():
        raise RuntimeError(f"Missing {method} optimizer state")
    # Compare content before retiring each source file. A retry merges any remainder.
    subprocess.run(args + ["--remove-source-files"] + paths, check=True)
    subprocess.run(ssh + [f"find {source} -depth -type d -empty -delete && test ! -e {source}"], check=True)
    print(f"Archived {method} checkpoints to {dest}", flush=True)
