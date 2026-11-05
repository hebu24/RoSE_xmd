#!/usr/bin/env bash
set -euo pipefail
# Usage: bash reproduce_pair.sh /absolute/new_output_root [--execute]
rose_root=/home/hebu/code/RoSE_xmd
pair_output=${1:?Provide a new absolute output root}
[[ "$pair_output" = /* && ! -e "$pair_output" ]] || { echo 'Output must be absolute and absent' >&2; exit 1; }
mode=${2:---dry-run}
[[ "$mode" == --execute || "$mode" == --dry-run ]] || exit 2
cd "$rose_root"
for key in ${!IP_@} ${!DP_@} ${!STC_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export PYTHONPATH="$rose_root/scripts/maniskill_paper_suite_20261102/source:$rose_root/scripts/dit_stc_20261102/source:$rose_root/scripts/maniskill_paper_suite_20261102/dependencies:$rose_root/scripts/maniskill_paper_suite_20261102:$rose_root/scripts/dit_stc_20261102:/home/hebu/code/ManiSkill"
for checkpoint in top_225000 top_255000 top_270000 latest; do
  checkpoint_path="$rose_root/outputs/dit_stc_20261102/PokeCube-v1/runs/dit_500_md300k/checkpoints/$checkpoint.pt"
  [[ -f "$checkpoint_path" ]] || exit 3
  for variant in plain repaint; do
    pair_command=("$rose_root/.venv/bin/python" "$rose_root/scripts/maniskill_paper_suite_20261102/repaint_eval.py" --checkpoint "$checkpoint_path" --dit-run "$rose_root/outputs/dit_stc_20261102/PokeCube-v1/runs/dit_500_md300k" --mam-work "$rose_root/outputs/mam_lift_poke_20261101/PokeCube-v1" --output "$pair_output/${checkpoint}_${variant}" --sources 20)
    if [[ "$variant" == plain ]]; then pair_command+=(--plain); fi
    printf '%q ' "${pair_command[@]}"; printf '\n'
    if [[ "$mode" == --execute ]]; then "${pair_command[@]}"; fi
  done
done
