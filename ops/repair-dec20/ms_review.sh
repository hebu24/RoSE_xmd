#!/bin/bash
set -euo pipefail
tasks=(LiftPegUpright-v1 PickCube-v1 PokeCube-v1)
cells=(0p20 0p50 ip stc)
index=${1:-${SLURM_ARRAY_TASK_ID:?expected cell index}}
task=${tasks[index%3]}
cell=${cells[index/3]}
case "$cell" in 0p20) cell=0p2;; 0p50) cell=0p5;; esac
root=/home/buh/rose-paper-dec10
base=/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20/maniskill
dest="$base/$task/$cell"
mkdir -p "$dest"
exec 8>"$dest/lock"
flock -n 8 || exit 73
if [[ -s "$dest/result.json" ]]; then exit 0; fi
scratch=
for p in "/scratch/$USER" /var/tmp /tmp; do
    [[ -d "$p" && -w "$p" ]] || continue
    if (( $(df -Pk "$p" | awk 'END{print $4}') > 22*1024*1024 )); then
        scratch=$(mktemp -d "$p/rose-ms-review-$SLURM_JOB_ID-XXXXXXXX")
        break
    fi
done
[[ -n "$scratch" ]]
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch/cache" MPLCONFIGDIR="$scratch/mpl" CUDA_CACHE_PATH="$scratch/cuda" ROSE_REVIEW_CELL="$cell"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONPATH="$root/ManiSkill"
py=/grogu/user/buh/envs/rose-paper-dec10-ms/.venv/bin/python
cd "$root"
if [[ "$cell" == 0p* ]]; then
    entry=fig4
    metric="$scratch/fig4/$task/runs/fig4_3D_points_${cell}_rescaled/eval_metrics.jsonl"
    receipt="$scratch/fig4/$task/fig4_3D_points_$cell.json"
else
    entry=joint
    metric="$scratch/joint/$task/runs/$cell/eval_metrics.jsonl"
    receipt="$scratch/joint/$task/$cell.done"
fi
echo "scratch=$scratch task=$task cell=$cell"
# Preserve partial output on failure for the event handler.
"$py" "$root/ops/repair-dec20/$entry.py" "$task"
cp "$metric" "$dest/eval_metrics.jsonl"
cp "$receipt" "$dest/result.next"
mv "$dest/result.next" "$dest/result.json"
rm -rf -- "$scratch"
