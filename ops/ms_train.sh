#!/bin/bash
set -euo pipefail
cd /home/buh/rose-paper-dec10
scratch=
for base in "${SLURM_TMPDIR:-}" /scratch/buh /tmp; do
    [[ -n "$base" ]] || continue
    mkdir -p "$base" 2>/dev/null || continue
    available=$(df -Pk "$base" | awk 'END {print $4}')
    inodes=$(df -Pi "$base" | awk 'END {print $4}')
    [[ "$available" =~ ^[0-9]+$ && "$inodes" =~ ^[0-9]+$ ]] || continue
    (( available >= 1024*1024 && inodes >= 512 )) || continue
    scratch=$(mktemp -d "$base/rose-ms-${SLURM_JOB_ID}-XXXXXXXX") || continue
    if dd if=/dev/zero of="$scratch/.write-test" bs=65536 count=1 conv=fsync status=none; then
        unlink "$scratch/.write-test"
        break
    fi
    rm -rf -- "$scratch"
    scratch=
done
[[ -n "$scratch" && -d "$scratch" ]] || { echo "No writable scratch for the RoSE allocation" >&2; exit 75; }
echo "RoSE scratch: $scratch"
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" MPLCONFIGDIR="$scratch/mpl" CUDA_CACHE_PATH="$scratch/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD/ManiSkill"
py=/grogu/user/buh/envs/rose-paper-dec10-ms/.venv/bin/python
nvidia-smi --query-gpu=uuid,name,driver_version --format=csv
"$py" "ops/$1.py" "$2"
