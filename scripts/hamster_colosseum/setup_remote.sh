#!/usr/bin/env bash
set -euo pipefail
cd /home/hebu/code/RoSE_xmd
mkdir -p third_party outputs/hamster_colosseum/setup
ROOT=$PWD
SIM=$ROOT/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
if [ ! -d "$SIM" ]; then
  curl --fail --location --retry 5 -C - -o third_party/coppeliasim.tar.xz https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz
  tar -xf third_party/coppeliasim.tar.xz -C third_party
fi
export COPPELIASIM_ROOT="$SIM"
export LD_LIBRARY_PATH="$SIM:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$SIM"
test -d third_party/PyRep || git clone --depth 1 --branch 4.1.0 https://github.com/stepjam/PyRep.git third_party/PyRep
if [ ! -d third_party/RLBench ]; then
  git clone https://github.com/stepjam/RLBench.git third_party/RLBench
  git -C third_party/RLBench checkout 7c3f425f4a0b6b5ce001ba7246354eb3c70555be
fi
if [ ! -d .venv-colosseum ]; then
  .python/bin/python -m venv .venv-colosseum
  echo "$ROOT/.venv/lib/python3.12/site-packages" > .venv-colosseum/lib/python3.12/site-packages/rose_shared_torch.pth
fi
PY=$ROOT/.venv-colosseum/bin/python
"$PY" -m pip install 'numpy==1.26.4' 'scipy==1.14.1' 'setuptools<81' wheel cffi pyquaternion natsort hydra-core 'gym==0.26.2' transforms3d
"$PY" -m pip install --use-pep517 --no-build-isolation --no-deps -e third_party/PyRep -e third_party/RLBench -e third_party/robot-colosseum
"$PY" -c 'import pyrep,rlbench,colosseum; print("Simulator imports OK")'
if [ ! -d .venv-hamster ]; then
  .python/bin/python -m venv .venv-hamster
  echo "$ROOT/.venv/lib/python3.12/site-packages" > .venv-hamster/lib/python3.12/site-packages/rose_shared_torch.pth
fi
HPY=$ROOT/.venv-hamster/bin/python
"$HPY" -m pip install 'transformers>=4.57,<4.58' 'huggingface_hub>=0.34,<1' accelerate safetensors timm einops fire 'numpy<2' 'scipy==1.14.1' 'opencv-python-headless<4.12'
"$HPY" -m pip install --no-deps -e third_party/3D_HAMSTER
HF_HUB_DISABLE_XET=1 "$HPY" -c 'from huggingface_hub import snapshot_download; print(snapshot_download("DAVIAN-Robotics/3D_HAMSTER", revision="ddc5987a56cdcb14e5e2297817612532e46e912b", local_dir="third_party/3D_HAMSTER/ckpt", ignore_patterns=["*.md","*.png","*.jpg"]))'
date -Is > outputs/hamster_colosseum/setup/READY
