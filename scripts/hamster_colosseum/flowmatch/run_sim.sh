#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export COPPELIASIM_ROOT="$PWD/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 ROSE_RENDERER=nvidia
export DISPLAY="${ROSE_NVIDIA_DISPLAY:-:1}"
export XAUTHORITY="${ROSE_NVIDIA_XAUTHORITY:-/run/user/1004/gdm/Xauthority}"
test -r "$XAUTHORITY"
exec .venv-3dfa/bin/python -u "$@"
