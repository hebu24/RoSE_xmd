"""Shared 500/100 ManiSkill splits, then the missing joint-training curves."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from omegaconf import OmegaConf
import torch

root = Path("/home/buh/rose-paper-dec10")
data = Path("/grogu/user/buh/data/rose-paper-dec10")
out = Path("/grogu/user/buh/outputs/rose-paper-dec10")
task = sys.argv[1]
review = os.environ.get("ROSE_REVIEW_CELL")
work = (Path(os.environ["TMPDIR"]) if review else out) / "joint" / task
work.mkdir(parents=True, exist_ok=True)
lock = (work/"worker.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
base = root / "scripts" / ("ip_pick_md20261028" if task=="PickCube-v1" else "mam_lift_poke_20261101")
dit = root/"scripts/dit_stc_20261102"
ms = root/"ManiSkill"
env = dict(os.environ)
def run(command):
    subprocess.run([sys.executable,*map(str,command)],cwd=work,env=env,check=True)
def paths(*items):
    env["PYTHONPATH"] = os.pathsep.join(map(str,[*items,ms]))
paths(base/"dependencies",base)
if review:
    original = json.loads((out/"joint"/task/"data/manifest.json").read_text())
if not (work/"data/manifest.json").exists():
    replay = Path((data/"ms"/task/"replay.done").read_text().strip())
    command = [base/"prepare.py", replay, work/"data"]
    if review:
        replay = Path(original["source"])
        ids = work / "normalization-train-ids.json"
        ids.write_text(json.dumps(original["source_ids"]["train"]))
        command = [root/"ops/repair-dec20/train_split.py",base/"prepare.py",ids,replay,work/"data"]
    if task!="PickCube-v1":
        command += ["--task",task,"--maniskill",ms]
    run(command)
if review:
    prepared = json.loads((work/"data/manifest.json").read_text())
    assert all(prepared[k] == original[k] for k in ("source_sha256","source_ids","source_seeds"))
if not review and not (work/"raw_data/manifest.json").exists():
    run([dit/"prepare_raw.py","--mam-work",work,"--output",work/"raw_data"])
stpm = (out/"joint"/task if review else work)/"stpm"
if not (stpm/"validated").exists():
    cfg = OmegaConf.load(work/"stpm_config.yaml")
    cfg.encoders.vision_ckpt = str(data/"clip-vit-base-patch32")
    assert cfg.optim.total_steps == 100000
    config = work/"stpm_grogu.yaml"
    OmegaConf.save(cfg, config)
    paths(dit/"STPM")
    trainer = "train_STPM.py" if task == "PickCube-v1" else "train_STPM_epoch_recovery.py"
    run([dit/"STPM"/trainer, "--config", config])
    payload = torch.load(stpm/"checkpoints/reward_final.pt",map_location="cpu",weights_only=False)
    assert payload["step"] == 100000 and all(t.isfinite().all() for t in payload["model"].values() if t.is_floating_point())
    del payload
    (stpm/"validated").write_text("100000\n")
for method in ("ip","dit","stc"):
    if review and method != review:
        continue
    marker = work/(method+".done")
    if marker.exists():
        continue
    args = json.loads((root/"ops/protocols"/task/(method+".json")).read_text())
    source = work/("raw_data" if method=="dit" else "data")
    args.update(demo_path=str(source/"train.h5"), eval_demo_metadata_path=str(source/"eval.json"), exp_name=method)
    if method == "ip":
        cfgdir = root/"scripts/ip_pick_debug_20261101" if task=="PickCube-v1" else base
        paths(cfgdir,base/"dependencies",base)
        env.update(IP_FIXED_STPM_LAYOUT="1" if task=="PickCube-v1" else "0")
        args.update(test_demo_path=str(source/"eval.h5"),action_norm_path=str(source/"train.h5"),
            stpm_ckpt_path=str(stpm/"checkpoints/reward_best.pt"),stpm_config_path=str(stpm/"config.yaml"))
        train = cfgdir/"source/train_ip_paper.py"
    else:
        paths(dit/"source",dit/"dependencies",dit)
        env["ROSE_PAIRED_DRIVER"] = str(root/"ops/paired.py")
        args.update(eval_demo_path=str(source/"eval.h5"), save_freq=5000)
        if method == "stc":
            args["action_norm_path"]=str(source/"train.h5")
        train=dit/"source"/("train_dp_paper.py" if method=="dit" else "train_stc_paper.py")
    assert args["total_iters"]==300000 and args["batch_size"]==128
    cmd=[train]
    for k,v in args.items():
        flag=k.replace("_","-")
        if isinstance(v,bool):
            cmd.append("--"+("" if v else "no-")+flag)
        elif v is not None:
            cmd.extend(["--"+flag,*map(str,v if isinstance(v,list) else [v])])
    run(cmd)
    metrics = [json.loads(l) for l in (work/"runs"/method/"eval_metrics.jsonl").read_text().splitlines()]
    expected = list(range(args["eval_freq"],300001,args["eval_freq"]))
    assert [r["iteration"] for r in metrics] == expected
    if method != "dit":
        assert all(r["ce_all_l2"] is not None for r in metrics)
    else:
        assert all(list((work/"paired"/f"{step:06d}").glob("repaint-*/metrics.json")) for step in range(5000,300001,5000))
    marker.write_text(json.dumps(dict(step=300000, evaluations=len(metrics))))
