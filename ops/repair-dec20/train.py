"""Train one corrected LIBERO-500 stage, in its own persistent output directory."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from dataset import DATA, build, digest, read
from microbatch import choose

ROOT = Path("/home/buh/rose-paper-dec10")
OUT = Path("/grogu/user/buh/outputs/rose-paper-dec10")
WORK = OUT / "repair-dec20"
SUITE = ROOT / "scripts/libero_paper_suite_20261104"


def dump(path, obj):
    tmp = path.with_suffix(".next")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def checkpoint_step(ck):
    state = ck / "training_state"
    step = int(ck.name)
    assert read(state / "training_step.json")["step"] == read(state / "scheduler_state.json")["last_epoch"] == step
    for file in ["paper_sampler.pt", "rng_state.safetensors", "optimizer_state.safetensors", "optimizer_param_groups.json"]:
        assert (state / file).stat().st_size
    assert (ck / "pretrained_model/model.safetensors").stat().st_size
    return step


def run(method):
    template = (SUITE / "configs" / f"{method}.json").read_text()
    cfg = json.loads(template.replace("/home/hebu/code/RoSE_xmd", str(ROOT)).replace(
        "/home/hebu/code/ManiSkill/pretrained/clip-vit-base-patch32", str(DATA / "clip-vit-base-patch32")))
    source = Path(cfg["dataset"]["root"]).resolve(strict=True)
    assert source == DATA / ("source/libero10_500_train" if method == "ip_random" else "refmix_train")
    scratch = Path(os.environ["TMPDIR"])
    inputs = scratch / "corrected_data"
    build(source, inputs)
    stable = WORK / f"data-{method}"
    tmp = stable.with_suffix(".next")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(inputs, target_is_directory=True)
    tmp.replace(stable)
    output = WORK / method
    cfg["dataset"]["root"] = str(stable)
    cfg.update(output_dir=str(output), save_freq=1000)
    target = 90000 if method == "ip_random" else cfg["steps"]
    assert cfg["seed"] == 1000 and cfg["eval"]["n_episodes"] == 50
    config = WORK / f"{method}.json"
    trainer = ROOT / "ops/train_mam_windows.py" if method in {"stc","ip_random","ip_refmix"} else SUITE / "train_recovery.py"
    env = dict(os.environ, ROSE_STOP_AT_STEP=str(target))
    if (method in {"dp", "dit", "stc", "ip_refmix"}
            and int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) >= 8
            and int(os.environ.get("SLURM_MEM_PER_NODE", 0)) >= 81920):
        cfg["num_workers"] = 8
        env["ROSE_CACHE_FRAMES"] = "1"
        trainer = ROOT / "ops/repair-dec20/train_cached.py"
    dump(config, cfg)
    ck = output / "checkpoints/last"
    step = 0
    if ck.is_dir():
        parent = ck.resolve(strict=True)
        step = checkpoint_step(parent)
        first = 90000 if method == "ip_refmix" else 0
        journal = output / "logs/eval_metrics.jsonl"
        rows = [json.loads(row)["step"] for row in journal.read_text().splitlines()] if journal.exists() else []
        assert rows == list(range(first+cfg["eval_freq"], step+1, cfg["eval_freq"]))
        cfgpath = parent / "pretrained_model/train_config.json"
        assert read(cfgpath)["dataset"]["root"] == str(stable)
        staged = scratch / "resume" / "checkpoints" / parent.name
        shutil.copytree(parent, staged)
        for file in parent.rglob("*"):
            if file.is_file():
                assert digest(file) == digest(staged / file.relative_to(parent))
        cmd = [str(ROOT / "ops/inspection-dec12-0600/resume_policy.py"),
               str(parent), str(staged), str(trainer),
               "--config_path="+str(staged/"pretrained_model/train_config.json"), "--resume=true"]
    elif method == "ip_refmix":
        parent = (WORK / "ip_random/checkpoints/last").resolve(strict=True)
        assert read(WORK/"ip_random.done.json")["step"] == 90000
        step = checkpoint_step(parent)
        assert step == 90000
        seed = scratch / "stage2_seed" / parent.name
        shutil.copytree(parent, seed)
        cfg["resume"] = True
        cfgpath = seed / "pretrained_model/train_config.json"
        dump(cfgpath, cfg)
        cmd = [str(trainer), "--config_path="+str(cfgpath), "--resume=true"]
    else:
        if output.exists():
            raise RuntimeError(f"Inspect unfinished attempt with no committed checkpoint: {output}")
        cmd = [str(trainer), "--config_path="+str(config)]
    if ck.is_dir():
        # Native resume reads the original saved configuration, including its old worker count.
        cmd.append("--num_workers=" + str(cfg["num_workers"]))
    selection = choose(method, cfg, trainer, scratch, env)
    selection.update(num_workers=cfg["num_workers"], cache_frames=env.get("ROSE_CACHE_FRAMES") == "1")
    env["ROSE_MICROBATCH"] = str(selection["microbatch"])
    selection.update(checkpoint_step=step, first_new_update=step+1, target=target,
                     job=os.environ["SLURM_JOB_ID"], slurm_step=os.environ.get("SLURM_STEP_ID", "batch"))
    # Remove only a rolled-back training suffix, after verifying the checkpoint,
    # while run.sh holds this method's exclusive lock. Completed evals stay intact.
    train_log = output / "logs/train_metrics.jsonl"
    if ck.is_dir() and train_log.exists():
        lines = train_log.read_text().splitlines(keepends=True)
        kept = [line for line in lines if json.loads(line)["step"] <= step]
        if len(kept) != len(lines):
            tmp = train_log.with_suffix(".next")
            tmp.write_text("".join(kept))
            tmp.replace(train_log)
    record = WORK / f"microbatch-{method}-{selection['job']}-{selection['slurm_step']}-{step}.json"
    dump(record, selection)
    print("Starting corrected training", json.dumps(selection), flush=True)
    subprocess.run([sys.executable, *cmd], env=env, check=True)
    assert checkpoint_step(ck.resolve(strict=True)) == target
    rows = [json.loads(line) for line in (output/"logs/eval_metrics.jsonl").read_text().splitlines()]
    first = 90000 if method == "ip_refmix" else 0
    assert [r["step"] for r in rows] == list(range(first+cfg["eval_freq"],target+1,cfg["eval_freq"]))
    for row in rows:
        metrics=row["metrics"]
        for mode in [metrics] + ([metrics["paired_repaint"]] if "paired_repaint" in metrics else []):
            episodes = mode["per_episode"]
            assert len(episodes)==50 and len({e["mam_episode_index"] for e in episodes})==50
            assert math.isclose(mode["overall"]["pc_success"],100*sum(e["success"] for e in episodes)/50)
    dump(WORK / f"{method}.done.json",dict(step=target,rounds=len(rows),output=str(output)))

if __name__ == "__main__":
    run(sys.argv[1])
