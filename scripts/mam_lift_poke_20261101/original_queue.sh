#!/bin/bash
set -euo pipefail

# Six-GPU equal-step MAM-Aug queue.

ROOT_DIR="/cephfs/shared/Yanbang/maniskill"
RUN_TAG="${RUN_TAG:-mam_aug500_onedemo_ddp6_mgeval_equalstep_20260819}"
CONTROL_DIR="${ROOT_DIR}/runs/_${RUN_TAG}"
SINGLEMASK_CONTROL_DIR="${ROOT_DIR}/runs/_singlemask_sc_mam_ddp4_mgeval_100k_20260819"
QUEUE_SHARD="${QUEUE_SHARD:?QUEUE_SHARD must be host_a or host_b}"
SKIP_SINGLEMASK_WAIT="${SKIP_SINGLEMASK_WAIT:-false}"
PYTHON_ENV="/cephfs/shared/Yanbang/envs/maniskill_py311"

cd "$ROOT_DIR"
mkdir -p "${CONTROL_DIR}/logs" "${CONTROL_DIR}/status"
export PATH="${PYTHON_ENV}/bin:${PATH}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/usr/local/nvidia-vulkan-575/lib:${PYTHON_ENV}/lib:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.json"
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

wait_for_singlemask_queue() {
  local pid_file="${SINGLEMASK_CONTROL_DIR}/status/queue_${QUEUE_SHARD}.pid"
  local wait_status="${CONTROL_DIR}/status/wait_${QUEUE_SHARD}.status"
  local queue_pid
  if [[ ! -f "$pid_file" ]]; then
    echo "single-mask queue pid file not found: $pid_file" >&2
    return 1
  fi
  queue_pid="$(cat "$pid_file")"
  while kill -0 "$queue_pid" 2>/dev/null; do
    printf 'WAITING host=%s singlemask_pid=%s checked=%s\n' \
      "$(hostname)" "$queue_pid" "$(date -Is)" > "$wait_status"
    sleep 60
  done
  printf 'READY host=%s singlemask_pid=%s time=%s\n' \
    "$(hostname)" "$queue_pid" "$(date -Is)" > "$wait_status"
}

task_paths() {
  local task="$1"
  case "$task" in
    PickCube)
      MAX_EPISODE_STEPS=160
      STPM_DIR="STPM_pickcube"
      ;;
    PokeCube)
      MAX_EPISODE_STEPS=160
      STPM_DIR="STPM_pokecube"
      ;;
    LiftPegUpright)
      MAX_EPISODE_STEPS=220
      STPM_DIR="STPM_liftpegupright"
      ;;
    *)
      echo "unknown task: $task" >&2
      return 2
      ;;
  esac
  ENV_ID="${task}-v1"
  RAW_DEMO_H5="demos/Stack/${ENV_ID}.rgb.pd_ee_pose.physx_cpu.h5"
  RAW_DEMO_JSON="demos/Stack/${ENV_ID}.rgb.pd_ee_pose.physx_cpu.json"
  PREPROCESSED_ROOT_DIR="demos/${task}/mam_aug500_onedemo_20260819"
  PREPROCESSED_DATA_PREFIX="${ENV_ID}_mam_aug500"
}

run_one() {
  local task="$1"
  local run_name="${RUN_TAG}_${task}"
  local log_file="${CONTROL_DIR}/logs/${run_name}.log"
  local status_file="${CONTROL_DIR}/status/${run_name}.status"
  local done_file="${CONTROL_DIR}/status/${run_name}.done"
  local checkpoint_dir="${ROOT_DIR}/runs/${run_name}/checkpoints"

  if [[ -f "$done_file" && -s "${checkpoint_dir}/best_eval_success_once.pt" ]]; then
    echo "[$(date -Is)] SKIP completed ${run_name}"
    return 0
  fi

  task_paths "$task"
  printf 'RUNNING host=%s started=%s\n' "$(hostname)" "$(date -Is)" > "$status_file"
  echo "[$(date -Is)] START ${run_name} on $(hostname)" | tee -a "$log_file"

  (
    unset PREPROCESSED_DATA_DIR PREPROCESSED_FILE_STEM DEMO_PATH TEST_DEMO_PATH
    export ENV_ID ACTION_DIM=7 EXP_NAME="$run_name" SEED=1
    export RAW_DEMO_H5 RAW_DEMO_JSON PREPROCESSED_ROOT_DIR PREPROCESSED_DATA_PREFIX
    export PREPROCESS_MASK_ASSIGN_MODE=one_demo_multi_mask
    export TRAIN_MASK_TYPE_LIST='["points","3D_points","3D_points","pose_motion_planning"]'
    export TRAIN_MASK_COMPOSITION_LIST='[0.25,0.25,0.25,0.25]'
    export TRAIN_MASK_RATIO_LIST='[1,1,0.2,0.2]'
    export EVAL_MASK_TYPE_LIST='["points","3D_points","3D_points","pose_motion_planning","mix0"]'
    export EVAL_MASK_COMPOSITION_LIST='[0.2,0.2,0.2,0.2,0.2]'
    export EVAL_MASK_RATIO_LIST='[1,1,0.2,0.2,1]'
    export STPM_CONFIG_PATH="${STPM_DIR}/config.yaml"
    export STPM_CKPT_PATH="${STPM_DIR}/checkpoints/reward_best.pt"
    export NUM_DEMOS=500 TOTAL_ITERS=300000 BATCH_SIZE=128 LR=5e-5
    export OBS_HORIZON=2 ACT_HORIZON=8 PRED_HORIZON=16
    export NOISE_MODEL=Transformer DIFFUSION_STEP_EMBED_DIM=64
    export DIT_HIDDEN_DIM=512 DIT_NUM_BLOCKS=6 DIT_DIM_FEEDFORWARD=2048
    export UNET_DIMS='256 512 1024' N_GROUPS=8
    export LONG_WINDOW_BACKWARD_LENGTH=0 LONG_WINDOW_FORWARD_LENGTH=32
    export SHORT_WINDOW_HORIZON=0 MAS_LONG_ENCODE_MODE=2DConv
    export MAS_LONG_CONV_OUTPUT_DIM=128 LOSS_MODE=average LOSS_MASK_AREA_WEIGHT=0
    # Equal-step comparison with the original 500-MAM run. In one-demo mode,
    # 20 source demos expand to 20 copies for each of the five eval mask slots,
    # preserving the original total of 100 rollout episodes. Use one env per
    # rank because 100 is not divisible by 6 ranks * 2 envs; this keeps the
    # distributed rollout total exactly 100 instead of overshooting to 104.
    export LOG_FREQ=1000 EVAL_FREQ=5000 SAVE_FREQ=0
    export NUM_EVAL_EPISODES=20 NUM_EVAL_DEMOS=20 NUM_EVAL_ENVS=1
    export MAX_EPISODE_STEPS CONTROL_MODE=pd_ee_pose OBS_MODE=rgb SIM_BACKEND=physx_cpu
    export NUM_DATALOAD_WORKERS=0 CAPTURE_VIDEO=false TRACK=false CUDA=true
    export TORCH_DETERMINISTIC=true INPAINTING=false NPROC_PER_NODE=6
    exec bash examples/baselines/diffusion_policy/run_mam.sh
  ) >> "$log_file" 2>&1

  if [[ ! -s "${checkpoint_dir}/best_eval_success_once.pt" ]]; then
    echo "missing best_eval_success_once.pt for ${run_name}" >&2
    return 1
  fi
  find "$checkpoint_dir" -maxdepth 1 -type f \
    ! -name 'best_eval_success_once.pt' -delete

  printf 'DONE host=%s finished=%s\n' "$(hostname)" "$(date -Is)" > "$status_file"
  touch "$done_file"
  echo "[$(date -Is)] DONE ${run_name}; retained best_eval_success_once.pt" | tee -a "$log_file"
}

if [[ "$SKIP_SINGLEMASK_WAIT" == "true" ]]; then
  printf 'READY host=%s reason=singlemask_relocated time=%s\n' \
    "$(hostname)" "$(date -Is)" > "${CONTROL_DIR}/status/wait_${QUEUE_SHARD}.status"
else
  wait_for_singlemask_queue
fi
printf 'RUNNING host=%s shard=%s started=%s\n' \
  "$(hostname)" "$QUEUE_SHARD" "$(date -Is)" > "${CONTROL_DIR}/status/queue_${QUEUE_SHARD}.status"

case "$QUEUE_SHARD" in
  host_a)
    run_one PokeCube
    run_one PickCube
    run_one LiftPegUpright
    ;;
  host_b)
    echo "host_b has four GPUs; all six-GPU MAM-Aug jobs run on host_a"
    ;;
  *)
    echo "QUEUE_SHARD must be host_a or host_b" >&2
    exit 2
    ;;
esac

printf 'DONE host=%s shard=%s finished=%s\n' \
  "$(hostname)" "$QUEUE_SHARD" "$(date -Is)" > "${CONTROL_DIR}/status/queue_${QUEUE_SHARD}.status"
