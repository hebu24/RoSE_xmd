#!/bin/bash
set -euo pipefail
method=${1:?expected method}
case "$method" in dp|dit|stc|ip_random|ip_refmix) ;; *) exit 2;; esac
root=/home/buh/rose-paper-dec10
out=/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20
data=/grogu/user/buh/data/rose-paper-dec10
envdir=/grogu/user/buh/envs/rose-libero1000
cd "$root"
umask 077
mkdir -p "$out"
exec 8>"$out/$method.lock"
flock -n 8 || exit 73
jobkey="$SLURM_JOB_ID-${SLURM_STEP_ID:-batch}"
finish() {
    status=$?
    if [[ "$status" == 0 && ! -s "$out/$method.done.json" ]]; then status=1; fi
    if [[ -n "${scratch:-}" && -d "$scratch" ]]; then rm -rf -- "$scratch"; fi
    printf '%s %s %s\n' "$method" "$jobkey" "$status" > "$out/terminal-$method-$jobkey.next"
    mv "$out/terminal-$method-$jobkey.next" "$out/terminal-$method-$jobkey"
    exit "$status"
}
trap finish EXIT
base=
for p in "/scratch/$USER" /var/tmp /tmp; do
    [[ -d "$p" && -w "$p" ]] || continue
    if [[ $(stat -f -c %T "$p") == tmpfs && ${SLURM_MEM_PER_NODE:-0} -lt 81920 ]]; then continue; fi
    if (( $(df -Pk "$p" | awk 'END{print $4}') > 48*1024*1024 )); then base="$p"; break; fi
done
[[ -n "$base" ]] || { echo 'Insufficient node scratch'; exit 75; }
scratch=$(mktemp -d "$base/rose-repair-$jobkey-XXXXXXXX")
export TMPDIR="$scratch" HF_DATASETS_CACHE="$scratch/datasets" XDG_CACHE_HOME="$scratch/cache"
export CUDA_CACHE_PATH="$scratch/cuda" TRITON_CACHE_DIR="$scratch/triton"
export HF_HOME=/grogu/user/buh/cache/rose-hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export LIBERO_ASSETS_PATH="$data/assets" LIBERO_CONFIG_PATH="$scratch/libero-config"
mkdir -p "$LIBERO_CONFIG_PATH" "$scratch/packages"
pkg="$envdir/lib/python3.12/site-packages/libero/libero"
printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s\nassets: %s\n' "$pkg" "$pkg" "$pkg" "$data" "$LIBERO_ASSETS_PATH" > "$LIBERO_CONFIG_PATH/config.yaml"
tar -xf /grogu/user/buh/cache/rose-transformers-5.5.4.tar -C "$scratch/packages"
export PYTHONPATH="$scratch/packages:$root/artifacts/libero_runtime_20261104/lerobot/src"
nvidia-smi --query-gpu=uuid,name,memory.total --format=csv
"$envdir/bin/python" "$root/ops/repair-dec20/train.py" "$method"
