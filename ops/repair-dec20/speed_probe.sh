#!/bin/bash
set -euo pipefail
root=/home/buh/rose-paper-dec10
out=/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20
hot=$(dirname "$(readlink -f "$out/data-dp")")
[[ -d "$hot/corrected_data" && -d "$hot/packages" ]]
export TMPDIR=$(mktemp -d "/tmp/rose-speed-$SLURM_JOB_ID-XXXXXX")
trap 'rm -rf -- "$TMPDIR"' EXIT
export HF_DATASETS_CACHE="$hot/datasets" XDG_CACHE_HOME="$TMPDIR/cache" HF_HOME=/grogu/user/buh/cache/rose-hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYOPENGL_PLATFORM=egl MUJOCO_GL=egl WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export LIBERO_CONFIG_PATH="$hot/libero-config" LIBERO_ASSETS_PATH=/grogu/user/buh/data/rose-paper-dec10/assets
export PYTHONPATH="$hot/packages:$root/artifacts/libero_runtime_20261104/lerobot/src"
cd "$root"
method=dp
if [[ $SLURM_ARRAY_TASK_ID == 1 ]]; then method=dit; fi
/grogu/user/buh/envs/rose-libero1000/bin/python "$root/ops/repair-dec20/speed_probe.py" "$method"
