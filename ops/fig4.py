"""Rebuild the archived held-out split and run just the outstanding corrected Figure 4 cells."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
from omegaconf import OmegaConf
import torch

root = Path("/home/buh/rose-paper-dec10")
archive = root / "ops/protocols"
suite = root / "scripts/maniskill_paper_suite_20261102"
debug = root / "scripts/dense_mask_debug_20261108"
dit = root / "scripts/dit_stc_20261102"
task = sys.argv[1]
review = os.environ.get("ROSE_REVIEW_CELL")
out = (Path(os.environ["TMPDIR"]) / "fig4" if review else Path("/grogu/user/buh/outputs/rose-paper-dec10/fig4")) / task
out.mkdir(parents=True, exist_ok=True)
lock = (out / "task.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
data = Path("/grogu/user/buh/data/rose-paper-dec10")
replay = Path((data / "ms" / task / "replay.done").read_text().strip())
base = out / "fig4_data"
base.mkdir(exist_ok=True)
ref = json.loads((archive / task / "split.json").read_text())
meta = json.loads(replay.with_suffix(".json").read_text())
by_seed = {row["episode_seed"]:row for row in meta["episodes"]}
if not (base / "complete.json").exists():
    common = []
    selected = []
    with h5py.File(replay) as source:
        for split, count in [("train",100), ("eval",80)]:
            assert len(ref["seeds"][split]) == count
            with h5py.File(base / (split+".writing"), "w") as target:
                for i, seed in enumerate(ref["seeds"][split]):
                    row = by_seed[seed]
                    group = source[f"traj_{row['episode_id']}"]
                    assert group["success"][()].any()
                    source.copy(group, target, name=f"traj_{i}")
                    selected.append(row["episode_id"])
                    common.append(dict(row, episode_id=len(common), source_episode_id=row["episode_id"]))
            (base / (split+".writing")).replace(base / (split+".h5"))
        assert len(set(selected)) == 180
        with h5py.File(base/"combined.writing","w") as target:
            for i, source_id in enumerate(selected):
                source.copy(f"traj_{source_id}",target,name=f"traj_{i}")
        (base/"combined.writing").replace(base/"combined.h5")
    (base/"combined.json").write_text(json.dumps(dict(meta, episodes=common)))
    (base/"complete.json").write_text(json.dumps(dict(seeds=ref["seeds"], source_ids=selected)))
stpm = out / "stpm"
stpm.mkdir(exist_ok=True)
cfg = OmegaConf.load(archive / task / "train100k.yaml")
cfg.general.repo_id = str(base/"train.h5")
cfg.general.state_norm_path = str(stpm/"state_norm.json")
cfg.general.output_dir = str(stpm)
cfg.encoders.vision_ckpt = str(data/"clip-vit-base-patch32")
assert cfg.optim.total_steps == 100000
stcfg = out / "fig4_stpm_config.yaml"
OmegaConf.save(cfg,stcfg)
env = dict(os.environ)
if not (stpm / "validated").exists():
    subprocess.run([sys.executable,str(debug/"rescaled/STPM/train_STPM.py"),"--config",str(stcfg)],env=env,check=True)
    checkpoint = torch.load(stpm/"checkpoints/reward_final.pt",map_location="cpu",weights_only=False)
    assert checkpoint["step"] == 100000
    assert all(v.isfinite().all() for v in checkpoint["model"].values() if v.is_floating_point())
    del checkpoint
    (stpm/"validated").write_text("100000\n")
env["PYTHONPATH"] = os.pathsep.join(map(str,[debug/"rescaled",suite/"source",dit/"source",suite/"dependencies",suite,dit,root/"ManiSkill"]))
for tag, ratio in [("0p5",0.5),("0p2",0.2),("7of15",7/15)]:
    if review and tag != review:
        continue
    if not review and task == "PokeCube-v1" and tag == "0p5":
        continue
    name = "fig4_3D_points_"+tag
    result = out / (name+".json")
    if result.exists():
        continue
    masks = out / "mask_data" / name
    if not (masks/"manifest.json").exists():
        prepare = [str(suite/"prepare100.py")]
        if review:
            ids = base / "normalization-train-ids.json"
            ids.write_text(json.dumps(list(range(100))))
            prepare = [str(root/"ops/repair-dec20/train_split.py"), *prepare, str(ids)]
        subprocess.run([sys.executable,*prepare,"--mam-work",str(out),"--work",str(out),
            "--mask-type","3D_points","--ratio",str(ratio),"--tag",name],cwd=out,env=env,check=True)
    args = json.loads((archive/task/(name+".json")).read_text())["args"]
    args.update(demo_path=str(masks/"train.h5"),test_demo_path=str(masks/"eval.h5"),
        eval_demo_metadata_path=str(masks/"eval.json"),action_norm_path=str(masks/"train.h5"),
        stpm_ckpt_path=str(stpm/"checkpoints/reward_best.pt"),stpm_config_path=str(stpm/"config.yaml"),
        exp_name=name+"_rescaled",num_eval_envs=4,num_dataload_workers=4)
    assert (args["total_iters"],args["batch_size"],args["num_eval_episodes"]) == (100000,64,80)
    cmd = [sys.executable,str(debug/"train_policy_rescaled.py")]
    for k,v in args.items():
        flag = k.replace("_","-")
        if isinstance(v,bool):
            cmd.append("--"+("" if v else "no-")+flag)
        elif v is not None:
            cmd.extend(["--"+flag, *map(str, v if isinstance(v,list) else [v])])
    subprocess.run(cmd,cwd=out,env=env,check=True)
    rows = [json.loads(line) for line in (out/"runs"/args["exp_name"]/"eval_metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == list(range(5000,100001,5000))
    result.write_text(json.dumps(dict(steps=100000, eval_points=len(rows), eval_episodes=80,
        top3_sr=sum(sorted(r["success_once"] for r in rows)[-3:])/3)))
