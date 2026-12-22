"""Choose a historically sized microbatch using disposable optimizer updates on the assigned GPU."""
import json
import math
import os
import statistics
import subprocess
import sys


def choose(method, cfg, trainer, scratch, base_env=None):
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    candidates = (32, 16, 8, 4, 2, 1) if cfg["batch_size"] == 128 else (24, 12, 8, 4, 2, 1)
    for micro in candidates:
        directory = scratch / f"probe-{micro}"
        config = scratch / f"probe-{micro}.json"
        trial = dict(cfg, output_dir=str(directory), resume=False, eval_freq=0,
                     log_freq=1, save_checkpoint=False)
        config.write_text(json.dumps(trial))
        log = scratch / f"probe-{micro}.log"
        env = dict(base_env if base_env is not None else os.environ, ROSE_MICROBATCH=str(micro), ROSE_STOP_AT_STEP="6")
        with log.open("w") as stream:
            result = subprocess.run([sys.executable, str(trainer), "--config_path="+str(config)],
                                    env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            tail = log.read_text()[-6000:]
            if "CUDA out of memory" in tail or "torch.OutOfMemoryError" in tail:
                print(f"{method} microbatch {micro} exceeds GPU memory", flush=True)
                continue
            raise RuntimeError(f"{method} microbatch probe failed ({result.returncode})\n{tail}")
        rows = [json.loads(line) for line in (directory/"logs/train_metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == list(range(1, 7))
        assert all(math.isfinite(r["metrics"][k]) for r in rows for k in ("loss", "grad_norm", "update_s"))
        wall = (rows[-1]["time"]-rows[1]["time"])/4
        compute = statistics.median(r["metrics"]["update_s"] for r in rows[2:])
        return dict(method=method, gpu=gpu, microbatch=micro, global_batch=cfg["batch_size"],
                    probe_updates=6, probe_compute_s=compute, probe_wall_s=wall)
    raise RuntimeError(f"No viable microbatch for {method} on {gpu}")
