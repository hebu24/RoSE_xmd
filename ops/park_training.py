"""Park a Grogu batch allocation after a full LIBERO checkpoint.

Run in an overlapping Slurm step of the allocation. The batch shell stays
stopped and owns its allocation until its existing time limit or user release.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

OUT = Path("/grogu/user/buh/outputs/rose-paper-dec10")


def read(path):
    return json.loads(path.read_text())


def batch_processes(job):
    raw = subprocess.check_output(["scontrol", "listpids", job], text=True)
    return {int(p) for line in raw.splitlines()[1:] if len(fields := line.split()) >= 3
            for p in fields[:1] if fields[1:3] == [job, "batch"] and p.isdecimal()}


def command(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except FileNotFoundError:
        return ""


def state(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]


def checkpoint_ready(run, target):
    ck = (run / "checkpoints/last").resolve(strict=True)
    step = int(ck.name)
    if step < target:
        return None
    ts = ck / "training_state"
    if read(ts / "training_step.json")["step"] != step or read(ts / "scheduler_state.json")["last_epoch"] != step:
        raise RuntimeError(f"Inconsistent checkpoint at {ck}")
    rows = [json.loads(line)["step"] for line in (run / "logs/eval_metrics.jsonl").read_text().splitlines()]
    cfg = read(ck / "pretrained_model/train_config.json")
    if rows != list(range(cfg["eval_freq"], step + 1, cfg["eval_freq"])):
        return None
    # A newer checkpoint in progress must finish before interrupting the trainer.
    if any(int(p.name) > step for p in ck.parent.glob("[0-9]*") if p.name.isdecimal()):
        return None
    return ck


def verify_state(ck):
    import torch
    from safetensors import safe_open
    ts = ck / "training_state"
    for path in (ck / "pretrained_model/model.safetensors", ts / "optimizer_state.safetensors",
                 ts / "rng_state.safetensors"):
        with safe_open(str(path), framework="pt", device="cpu") as data:
            if not data.keys():
                raise RuntimeError(f"Empty tensor archive {path}")
    sampler = torch.load(ts / "paper_sampler.pt", map_location="cpu", weights_only=False)
    assert sampler["step"] == int(ck.name) and sampler["order"].numel() >= sampler["used"] > 0
    assert read(ts / "optimizer_param_groups.json")


def park(job, method, target, notice):
    run = OUT / method
    job_processes = batch_processes(job)
    def is_batch_shell(pid):
        return (f"/job{job}/slurm_script" in command(pid)
                or command(pid).strip() == f"bash ops/job.sh policy {method}")
    batch, = (p for p in job_processes if is_batch_shell(p))
    owner, = (p for p in job_processes if f"/ops/policy.py {method} " in command(p))
    assert Path(f"/proc/{owner}").stat().st_uid == os.getuid()
    while True:
        ck = checkpoint_ready(run, 0 if notice.with_suffix(".now").is_file() else target)
        if ck is not None:
            verify_state(ck)
            if checkpoint_ready(run, int(ck.name)) == ck:
                break
        time.sleep(2)
    # Stop the shell first so that reaping the training child does not end the job.
    assert owner in batch_processes(job) and is_batch_shell(batch)
    os.kill(batch, signal.SIGSTOP)
    for _ in range(50):
        if state(batch) in ("T", "t"):
            break
        time.sleep(.1)
    assert state(batch) in ("T", "t")
    for pid in batch_processes(job) - {batch}:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(3)
    for pid in batch_processes(job) - {batch}:
        if command(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    with (OUT / f"{method}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert checkpoint_ready(run, int(ck.name)) == ck
        log = run / "logs/train_metrics.jsonl"
        lines = log.read_text().splitlines(keepends=True)
        kept = [line for line in lines if json.loads(line)["step"] <= int(ck.name)]
        if len(kept) != len(lines):
            temp = log.with_suffix(".park.tmp")
            temp.write_text("".join(kept))
            temp.replace(log)
        receipt = {"job": job, "method": method, "step": int(ck.name), "checkpoint": str(ck),
                   "batch_shell": batch, "discarded_log_rows": len(lines) - len(kept)}
        temp = notice.with_suffix(".tmp")
        temp.write_text(json.dumps(receipt, indent=2) + "\n")
        temp.replace(notice)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["dp", "dit", "stc", "ip_random"])
    parser.add_argument("target", type=int)
    parser.add_argument("--receipt-dir", default="manual-dec19")
    args = parser.parse_args()
    job = os.environ["SLURM_JOB_ID"]
    notice = OUT / args.receipt_dir / (job + ".json")
    notice.parent.mkdir(exist_ok=True)
    if not notice.exists():
        park(job, args.method, args.target, notice)
