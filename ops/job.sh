#!/bin/bash
set -euo pipefail
root=/home/buh/rose-paper-dec10
data=/grogu/user/buh/data/rose-paper-dec10
out=/grogu/user/buh/outputs/rose-paper-dec10
cd "$root"
scratchbase=
for candidate in "${SLURM_TMPDIR:-}" /scratch/buh /tmp; do
    [[ -n "$candidate" ]] || continue
    mkdir -p "$candidate" 2>/dev/null && test -w "$candidate" || continue
    if [[ "$1" == policy ]]; then
        # Training and fixed-reference evaluation both materialize Parquet as Arrow.
        # Cover both datasets, unpacked runtime dependencies and transient writes.
        free_kib=$(df -Pk "$candidate" | awk 'END{print $4}')
        free_inodes=$(df -Pi "$candidate" | awk 'END{print $4}')
        echo "scratch candidate $candidate: free KiB=$free_kib, free inodes=$free_inodes"
        (( free_kib >= 16 * 1024 * 1024 && free_inodes > 10000 )) || continue
    fi
    scratchbase=$candidate
    break
done
[[ -n "$scratchbase" ]] || { echo "No suitable scratch filesystem on $SLURMD_NODENAME" >&2; exit 75; }
if [[ "$1" == policy ]]; then export ROSE_POLICY_SCRATCH_CHECKED=1; fi
scratch=$(mktemp -d "$scratchbase/rose-paper-${SLURM_JOB_ID}-XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" HF_DATASETS_CACHE="$scratch/datasets" XDG_CACHE_HOME="$scratch/cache"
export CUDA_CACHE_PATH="$scratch/cuda" TRITON_CACHE_DIR="$scratch/triton"
export HF_HOME=/grogu/user/buh/cache/rose-hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
if [[ "$1" == verify ]]; then
    cd "$data"
    sha256sum --quiet -c "$root/ops/libero.sha256"
    exit
fi
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv
case "$1" in
    stpm|policy)
        envdir=/grogu/user/buh/envs/rose-libero1000
        export LIBERO_ASSETS_PATH="$data/assets" LIBERO_CONFIG_PATH="$scratch/libero-config"
        mkdir -p "$LIBERO_CONFIG_PATH" "$scratch/packages"
        pkg="$envdir/lib/python3.12/site-packages/libero/libero"
        printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s\nassets: %s\n' "$pkg" "$pkg" "$pkg" "$data" "$LIBERO_ASSETS_PATH" > "$LIBERO_CONFIG_PATH/config.yaml"
        tar -xf /grogu/user/buh/cache/rose-transformers-5.5.4.tar -C "$scratch/packages"
        export PYTHONPATH="$scratch/packages:$root/artifacts/libero_runtime_20261104/lerobot/src"
        if [[ "$1" == stpm ]]; then
            "$envdir/bin/python" "$root/ops/stpm.py" "$SLURM_ARRAY_TASK_ID"
        else
            "$envdir/bin/python" "$root/ops/policy.py" "$2"
        fi
        ;;
    ms)
        py=/grogu/user/buh/envs/rose-paper-dec10-ms/.venv/bin/python
        export PYTHONPATH="$root/ManiSkill" MPLCONFIGDIR="$scratch/mpl"
        "$py" -c 'import torch; x=torch.ones(4,device="cuda",requires_grad=True); x.sum().backward(); assert x.grad.sum()==4'
        task=$2
        dest="$data/ms/$task"
        mkdir -p "$dest"
        exec 9>"$dest/lock"
        flock -n 9
        if [[ -f "$dest/replay.done" ]]; then exit; fi
        if [[ "$task" == PickCube-v1 ]]; then
            if [[ ! -f "$dest/official/trajectory.h5" ]]; then
                mkdir -p "$dest/official"
                unzip -jo "$data/PickCube-v1.zip" '*/motionplanning/trajectory.h5' '*/motionplanning/trajectory.json' -d "$dest/official"
            fi
            raw="$dest/official/trajectory.h5"
        else
            if [[ ! -f "$dest/collected.done" ]]; then
                rawdir="$dest/collect-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
                "$py" scripts/baselines/md20261028/collect.py --task "$task" --count 640 --start-seed 290000 --numpy-compat "$root/ops/numpy1" --output "$rawdir"
                realpath "$rawdir/$task/motionplanning/trajectory.h5" > "$dest/collected.done"
            fi
            raw=$(cat "$dest/collected.done")
        fi
        replaydir="$dest/replay-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}"
        mkdir "$replaydir"
        ln -s "$raw" "$replaydir/trajectory.h5"
        ln -s "${raw%.h5}.json" "$replaydir/trajectory.json"
        "$py" scripts/baselines/md20261028/replay.py --traj-path "$replaydir/trajectory.h5" --obs-mode rgb --target-control-mode pd_ee_pose --sim-backend physx_cpu --save-traj --num-envs 4 --count 640
        "$py" - "$replaydir" "$dest" <<'PY'
import h5py, json, sys
from pathlib import Path
d, dest = map(Path,sys.argv[1:])
p = d / "trajectory.rgb.pd_ee_pose.physx_cpu.h5"
with h5py.File(p) as f:
    n = len(f)
    assert n >= 600 and len(json.loads(p.with_suffix(".json").read_text())["episodes"]) == n
(dest / "replay.done").write_text(str(p))
PY
        ;;
esac
