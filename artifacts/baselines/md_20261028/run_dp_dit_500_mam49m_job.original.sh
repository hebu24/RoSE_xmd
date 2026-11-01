#!/bin/bash
set -euo pipefail

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
PYTHON_BIN="/cephfs/shared/Yanbang/envs/maniskill_py311/bin/python"
QUEUE_DIR="${ROOT_DIR}/runs/multigpu_eval_queue_dp_dit_500_mam49m_20260818"
JOB_INDEX="${1:?usage: $0 JOB_INDEX}"

EXP_NAMES=(
  "dit500_mambackbone_LiftPegUpright_s1_300k_20260818"
  "unet500_mam49m_LiftPegUpright_s1_300k_20260818"
  "dit500_mambackbone_PickCube_s1_300k_20260818"
  "unet500_mam49m_PickCube_s1_300k_20260818"
  "dit500_mambackbone_PokeCube_s1_300k_20260818"
  "unet500_mam49m_PokeCube_s1_300k_20260818"
)
ENV_IDS=(
  "LiftPegUpright-v1" "LiftPegUpright-v1"
  "PickCube-v1" "PickCube-v1"
  "PokeCube-v1" "PokeCube-v1"
)
NOISE_MODELS=("Transformer" "Unet" "Transformer" "Unet" "Transformer" "Unet")
MAX_STEPS=(220 220 160 160 160 160)
TRAIN_PATHS=(
  "demos/baseline_splits/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_s0/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_split-s0_train.h5"
  "demos/baseline_splits/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_s0/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_split-s0_train.h5"
  "demos/baseline_splits/PickCube-v1_data_1_rgb_s0/PickCube-v1_data_1_rgb_split-s0_train.h5"
  "demos/baseline_splits/PickCube-v1_data_1_rgb_s0/PickCube-v1_data_1_rgb_split-s0_train.h5"
  "demos/baseline_splits/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_s0/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_split-s0_train.h5"
  "demos/baseline_splits/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_s0/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_split-s0_train.h5"
)
EVAL_PATHS=(
  "demos/baseline_splits/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_s0/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_split-s0_eval.h5"
  "demos/baseline_splits/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_s0/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_split-s0_eval.h5"
  "demos/baseline_splits/PickCube-v1_data_1_rgb_s0/PickCube-v1_data_1_rgb_split-s0_eval.h5"
  "demos/baseline_splits/PickCube-v1_data_1_rgb_s0/PickCube-v1_data_1_rgb_split-s0_eval.h5"
  "demos/baseline_splits/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_s0/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_split-s0_eval.h5"
  "demos/baseline_splits/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_s0/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_split-s0_eval.h5"
)
EVAL_META_PATHS=(
  "demos/baseline_splits/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_s0/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_split-s0_eval.json"
  "demos/baseline_splits/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_s0/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_split-s0_eval.json"
  "demos/baseline_splits/PickCube-v1_data_1_rgb_s0/PickCube-v1_data_1_rgb_split-s0_eval.json"
  "demos/baseline_splits/PickCube-v1_data_1_rgb_s0/PickCube-v1_data_1_rgb_split-s0_eval.json"
  "demos/baseline_splits/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_s0/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_split-s0_eval.json"
  "demos/baseline_splits/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_s0/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_split-s0_eval.json"
)
ACTION_NORM_PATHS=(
  "demos/baseline_splits/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_s0/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_split-s0_train.first500.action_norm.json"
  "demos/baseline_splits/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_s0/LiftPegUpright-v1.rgb.pd_ee_pose.physx_cpu_split-s0_train.first500.action_norm.json"
  "demos/baseline_splits/PickCube-v1_data_1_rgb_s0/PickCube-v1_data_1_rgb_split-s0_train.first500.action_norm.json"
  "demos/baseline_splits/PickCube-v1_data_1_rgb_s0/PickCube-v1_data_1_rgb_split-s0_train.first500.action_norm.json"
  "demos/baseline_splits/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_s0/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_split-s0_train.first500.action_norm.json"
  "demos/baseline_splits/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_s0/PokeCube-v1.rgb.pd_ee_pose.physx_cpu_split-s0_train.first500.action_norm.json"
)

if (( JOB_INDEX < 0 || JOB_INDEX >= ${#EXP_NAMES[@]} )); then
  echo "invalid JOB_INDEX=${JOB_INDEX}" >&2
  exit 2
fi

cd "$ROOT_DIR"
echo "[job] index=${JOB_INDEX} exp=${EXP_NAMES[$JOB_INDEX]} env=${ENV_IDS[$JOB_INDEX]} noise=${NOISE_MODELS[$JOB_INDEX]}"
echo "[job] host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

EXP_NAME="${EXP_NAMES[$JOB_INDEX]}" \
ENV_ID="${ENV_IDS[$JOB_INDEX]}" \
NOISE_MODEL="${NOISE_MODELS[$JOB_INDEX]}" \
DEMO_PATH="${TRAIN_PATHS[$JOB_INDEX]}" \
EVAL_DEMO_PATH="${EVAL_PATHS[$JOB_INDEX]}" \
EVAL_DEMO_METADATA_PATH="${EVAL_META_PATHS[$JOB_INDEX]}" \
ACTION_NORM_PATH="${ACTION_NORM_PATHS[$JOB_INDEX]}" \
MAX_EPISODE_STEPS="${MAX_STEPS[$JOB_INDEX]}" \
PYTHON_BIN="$PYTHON_BIN" \
USE_PREPARED_SPLIT=true \
NUM_DEMOS=500 \
NUM_EVAL_DEMOS=100 \
NUM_EVAL_EPISODES=100 \
NUM_EVAL_ENVS=1 \
TOTAL_ITERS=300000 \
BATCH_SIZE=128 \
LR=5e-5 \
OBS_HORIZON=2 \
ACT_HORIZON=8 \
PRED_HORIZON=16 \
DIFFUSION_STEP_EMBED_DIM=64 \
DIT_HIDDEN_DIM=512 \
DIT_NUM_BLOCKS=6 \
DIT_DIM_FEEDFORWARD=2048 \
UNET_DIMS="200 432 840" \
N_GROUPS=8 \
VISION_ENCODER=resnet \
OBS_MODE=rgb \
ACTION_DIM=7 \
ACTION_ROBUST_MARGIN=0 \
LOG_FREQ=1000 \
EVAL_FREQ=15000 \
SAVE_FREQ=10000 \
EXTERNAL_EVAL_QUEUE_DIR="$QUEUE_DIR" \
EXTERNAL_EVAL_NUM_GPUS=4 \
EXTERNAL_EVAL_ENVS_PER_GPU=5 \
NUM_DATALOAD_WORKERS=4 \
CONTROL_MODE=pd_ee_pose \
SIM_BACKEND=physx_cpu \
TRACK=false \
CAPTURE_VIDEO=false \
TORCH_DETERMINISTIC=true \
DEMO_TYPE="baseline500_${NOISE_MODELS[$JOB_INDEX]}_mam49m" \
bash examples/baselines/diffusion_policy/run_baseline.sh
