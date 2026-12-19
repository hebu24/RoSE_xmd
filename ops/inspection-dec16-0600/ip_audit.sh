#!/bin/bash
set -euo pipefail
set -- policy
root=/home/buh/rose-paper-dec10
data=/grogu/user/buh/data/rose-paper-dec10
out=/grogu/user/buh/outputs/rose-paper-dec10
cd "$root"
scratchbase=
for candidate in /scratch/buh "${SLURM_TMPDIR:-}" /tmp; do
    [[ -n "$candidate" ]] || continue
    mkdir -p "$candidate" 2>/dev/null && test -w "$candidate" || continue
    [[ $(stat -f -c %T "$candidate") != tmpfs ]] || continue
    if [[ "$1" == policy ]]; then
        # Training and fixed-reference evaluation both materialize Parquet as Arrow.
        # Cover both datasets, unpacked runtime dependencies and transient writes.
        free_kib=$(df -Pk "$candidate" | awk 'END{print $4}')
        free_inodes=$(df -Pi "$candidate" | awk 'END{print $4}')
        echo "scratch candidate $candidate: free KiB=$free_kib, free inodes=$free_inodes"
        (( free_kib >= 12 * 1024 * 1024 && free_inodes > 10000 )) || continue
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
        "$envdir/bin/python" "$root/ops/inspection-dec16-0600/ip_audit.py"
        ;;
esac
