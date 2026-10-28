"""Launch an archived baseline with explicit resolved parameters (dry run by default)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--maniskill-root", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--execute", action="store_true")
    cli = parser.parse_args()
    config = json.loads(cli.config.read_text())
    if Path(cli.exp_name).name != cli.exp_name or cli.exp_name in (".", ".."):
        parser.error("exp-name must be a single directory name")
    work = ROOT / "outputs/baselines"
    run = work / "runs" / cli.exp_name
    if run.exists():
        parser.error(f"Refusing to overwrite existing run: {run}")
    manifest = json.loads((ROOT / "artifacts/baselines/source_sha256.json").read_text())
    for name, expected in manifest.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archived source changed: {name}")
    args = dict(config["args"])
    args["exp_name"] = cli.exp_name
    for key in ("demo_path", "eval_demo_path", "eval_demo_metadata_path"):
        args[key] = str(ROOT / args[key])
        if not Path(args[key]).is_file():
            raise FileNotFoundError(args[key])
    # Verify original data identity; full HDF5 hashes also detect altered labels/images.
    data_manifest = json.loads((ROOT / "artifacts/baselines/remote_environment.json").read_text())["data"]
    data_manifest.update(json.loads((ROOT / "artifacts/baselines/local_environment.json").read_text())["data"])
    for key in ("demo_path", "eval_demo_path", "eval_demo_metadata_path"):
        path = Path(args[key])
        rel = str(path.relative_to(ROOT))
        if rel in data_manifest:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != data_manifest[rel]["sha256"]:
                raise ValueError(f"Data differs from archived experiment: {rel}")
    cmd = [cli.python, str(ROOT / config["source"] / "train_dp.py")]
    for key, value in args.items():
        flag = key.replace("_", "-")
        if value is None:
            continue
        if isinstance(value, bool):
            cmd.append("--" + ("" if value else "no-") + flag)
        else:
            cmd.append("--" + flag)
            cmd.extend(str(v) for v in (value if isinstance(value, list) else [value]))
    env = {k: v for k, v in os.environ.items() if not k.startswith("DP_")}
    env.update(config["environment"])
    env.update(CUDA_VISIBLE_DEVICES=cli.gpu, PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join([
        str(ROOT / config["overlay_source"]),
        str(ROOT / config["dependency_source"]),
        str(cli.maniskill_root.resolve()),
    ])
    env["MPLCONFIGDIR"] = str(work / "matplotlib")
    print(shlex.join(cmd), flush=True)
    print("cwd:", work, "GPU:", cli.gpu, flush=True)
    if not cli.execute:
        print("Dry run passed. Add --execute to train.")
        return
    run.mkdir(parents=True)
    (run / "resolved_launch.json").write_text(json.dumps({
        "argv": cmd, "config": config, "resolved_args": args,
        "environment": {k: env[k] for k in [*config["environment"], "CUDA_VISIBLE_DEVICES", "PYTHONPATH"]},
    }, indent=2))
    state = run / "status.json"
    with (run / "train.log").open("w") as log:
        child = subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
        state.write_text(json.dumps({"state": "RUNNING", "pid": child.pid}))
        rc = child.wait()
    state.write_text(json.dumps({"state": "DONE" if rc == 0 else "FAILED", "returncode": rc}))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
