"""Submit one paper-protocol LIBERO policy stage inside its Slurm allocation."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path("/home/buh/rose-paper-dec10")
# Slurm retains the batch script submitted with a pending job. Dispatch older
# allocations through the current scratch check before starting the trainer.
if os.environ.get("SLURM_JOB_ID") and os.environ.get("ROSE_POLICY_SCRATCH_CHECKED") != "1":
    os.execv("/bin/bash", ["bash", str(root / "ops/job.sh"), "policy", sys.argv[1]])

import torch

suite = root / "scripts/libero_paper_suite_20261104"
out = Path("/grogu/user/buh/outputs/rose-paper-dec10")
data = Path("/grogu/user/buh/data/rose-paper-dec10")
method = sys.argv[1]
budget = {"dp":200000, "dit":200000, "stc":300000, "ip_random":90000, "ip_refmix":180000}[method]
run = out / method
lock = (out / f"{method}.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
marker = out / f"{method}.done"
if marker.exists():
    sys.exit(0)
assert all((out / f"stpm_task{i}.done").exists() for i in range(10))
x = torch.ones(4, device="cuda", requires_grad=True)
x.square().sum().backward()
assert x.grad.sum() == 8

def atomic_json(path, value):
    tmp = path.with_suffix(".next")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def step_of(checkpoint):
    state = checkpoint / "training_state"
    for name in ("rng_state.safetensors", "scheduler_state.json", "optimizer_state.safetensors",
                 "optimizer_param_groups.json", "training_step.json", "paper_sampler.pt"):
        assert (state / name).stat().st_size > 0, (checkpoint, name)
    assert (checkpoint / "pretrained_model/model.safetensors").stat().st_size > 0
    return json.loads((state / "training_step.json").read_text())["step"]

config_text = (suite / "configs" / f"{method}.json").read_text()
config_text = config_text.replace("/home/hebu/code/RoSE_xmd", str(root))
config_text = config_text.replace("/home/hebu/code/ManiSkill/pretrained/clip-vit-base-patch32", str(data / "clip-vit-base-patch32"))
cfg = json.loads(config_text)
cfg["output_dir"] = str(run)
expected_data = data / ("source/libero10_500_train" if method == "ip_random" else "refmix_train")
assert Path(cfg["dataset"]["root"]).resolve() == expected_data
if method == "ip_random":
    subprocess.run(["sha256sum","--quiet","-c",str(root/"ops/ip-random.sha256")], cwd=data, check=True)
assert cfg["steps"] == (180000 if method.startswith("ip_") else budget)
assert cfg["batch_size"] == (128 if method in ("dp","dit") else 96)
# More frequent recovery files, retaining the original validation frequency.
cfg["save_freq"] = 1000
config = out / f"{method}.config.json"
atomic_json(config, cfg)
last = run / "checkpoints/last"
step = step_of(last) if last.is_dir() else 0
if step:
    journal = run / "logs/eval_metrics.jsonl"
    recorded = [json.loads(row)["step"] for row in journal.read_text().splitlines()] if journal.exists() else []
    begin = 90000 if method == "ip_refmix" else 0
    assert recorded == list(range(begin + cfg["eval_freq"], step + 1, cfg["eval_freq"])), "Inspect interrupted evaluation before resume"
    config = last.resolve() / "pretrained_model/train_config.json"
elif run.exists():
    raise RuntimeError(f"Inspect interrupted output with no complete training checkpoint: {run}")
elif method == "ip_refmix":
    source = (out / "ip_random/checkpoints/last").resolve(strict=True)
    assert step_of(source) == 90000
    seed = out / "stage2_seed" / source.name
    if not seed.exists():
        staging = seed.parent / f"preparing-{os.environ['SLURM_JOB_ID']}"
        shutil.copytree(source, staging, copy_function=os.link)
        cfg.update(resume=True)
        atomic_json(staging / "pretrained_model/train_config.json", cfg)
        staging.rename(seed)
    config = seed / "pretrained_model/train_config.json"
    step = step_of(seed)
env = dict(os.environ, ROSE_MICROBATCH="1")
if method == "ip_random":
    env["ROSE_STOP_AT_STEP"] = "90000"
if step < budget:
    trainer = root / "ops/train_mam_windows.py" if method in ("stc", "ip_random", "ip_refmix") else suite / "train_recovery.py"
    if step:
        # Use node-local inodes for mmap-backed model and optimizer state.
        # Keep the stage2_seed parent name for the sampler handoff.
        source = config.parents[1]
        scratch = Path(os.environ["TMPDIR"])
        required = sum(p.stat().st_size for p in source.rglob("*") if p.is_file())
        assert shutil.disk_usage(scratch).free >= required + 12 * 1024**3
        local = scratch / "resume" / source.parent.name / source.name
        def verified_copy(src, dst):
            shutil.copyfile(src, dst)
            with open(src, "rb") as left, open(dst, "rb") as right:
                assert hashlib.file_digest(left, "sha256").digest() == hashlib.file_digest(right, "sha256").digest()
            return dst
        shutil.copytree(source, local, copy_function=verified_copy)
        config = local / "pretrained_model" / "train_config.json"
        print(f"Staged and SHA-verified full resume state {source} in job scratch", flush=True)
    cmd = [sys.executable, str(trainer), "--config_path="+str(config)]
    if step:
        from safetensors import safe_open
        state_dir = config.parents[1] / "training_state"
        for name, required in [("rng_state.safetensors", {"torch_rng_state", "torch_cuda_rng_state", "np_rng_state_values", "py_rng_state"}),
                               ("optimizer_state.safetensors", set())]:
            with safe_open(state_dir / name, framework="pt", device="cpu") as f:
                assert f.keys() and required.issubset(f.keys())
                if name.startswith("optimizer"):
                    for key in f.keys():
                        t = f.get_tensor(key)
                        if t.is_floating_point():
                            for chunk in t.reshape(-1).split(1000000):
                                assert torch.isfinite(chunk).all(), (name, key)
        assert json.loads((state_dir / "scheduler_state.json").read_text())["last_epoch"] == step
        sample = torch.load(state_dir / "paper_sampler.pt", map_location="cpu", weights_only=False)
        assert sample["step"] == step and sample["order"].numel() >= sample["used"] > 0
        with safe_open(config.parent / "model.safetensors", framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if tensor.is_floating_point():
                    assert all(torch.isfinite(c).all() for c in tensor.reshape(-1).split(1000000)), key
        print(f"Verified full policy state at update {step}", flush=True)
        cmd[1:1] = [str(root/"ops/inspection-dec12-0600/resume_policy.py"), str(source), str(local)]
        cmd.append("--resume=true")
    subprocess.run(cmd, env=env, check=True)
assert step_of(last) == budget
history = [json.loads(line) for line in (run/"logs/eval_metrics.jsonl").read_text().splitlines()]
first_step = 90000 if method == "ip_refmix" else 0
expected = list(range(first_step+cfg["eval_freq"], budget+1, cfg["eval_freq"]))
assert [row["step"] for row in history] == expected, "Inspect missing or repeated evaluations"
def validate_eval(row, episodes):
    entries = row["per_episode"]
    assert len(entries) == episodes
    assert {e["mam_episode_index"] for e in entries} == set(range(episodes))
    assert sorted(sum(e["task_id"] == t for e in entries) for t in range(10)) == [episodes // 10] * 10
    assert all(e["n_constraints"] > 0 and math.isfinite(e["ce_l2"]) for e in entries)
    sr = sum(e["success"] for e in entries) * 100 / episodes
    ce = sum(e["ce_l2"] for e in entries) / episodes
    assert math.isclose(sr, row["overall"]["pc_success"], abs_tol=1e-5)
    assert math.isclose(ce, row["overall"]["ce_l2_all"], abs_tol=1e-8)
    fields = ("mam_episode_index", "task_id", "source_episode_id", "init_state_id", "mask_type_slot", "diffusion_seed")
    return [tuple(e[k] for k in fields) for e in entries]

def validate_pair(row, episodes):
    ids = validate_eval(row, episodes)
    if method != "stc":
        assert ids == validate_eval(row["paired_repaint"], episodes)

for row in history:
    validate_pair(row["metrics"], 50)
if method != "ip_random":
    for ckpt in sorted((run / "checkpoints").iterdir()):
        if not ckpt.name.isdigit():
            continue
        report = run / "audit100" / f"{ckpt.name}.json"
        if not report.exists():
            staged = report.with_suffix(".next")
            from retained_cache import find_audit
            cached = find_audit(ckpt, method)
            if cached is None:
                subprocess.run([sys.executable, str(suite/"evaluate.py"), "--checkpoint",
                                str(ckpt/"pretrained_model"), "--output", str(staged)], env=env, check=True)
            else:
                staged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, staged)
                print(f"Reusing verified retained audit {cached} for {method} {ckpt.name}", flush=True)
            audit = json.loads(staged.read_text())
            validate_pair(audit, 100)
            staged.replace(report)
        else:
            validate_pair(json.loads(report.read_text()), 100)
atomic_json(marker, dict(method=method, step=budget, job=os.environ["SLURM_JOB_ID"]))
