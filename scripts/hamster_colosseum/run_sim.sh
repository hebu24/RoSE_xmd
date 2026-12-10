#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export COPPELIASIM_ROOT="$PWD/third_party/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export LP_NUM_THREADS=2
export ROSE_RENDERER="${ROSE_RENDERER:-nvidia}"
if [ "$ROSE_RENDERER" = nvidia ]; then
  export DISPLAY="${ROSE_NVIDIA_DISPLAY:-:1}"
  export XAUTHORITY="${ROSE_NVIDIA_XAUTHORITY:-/run/user/1004/gdm/Xauthority}"
  test -r "$XAUTHORITY" || { echo "NVIDIA X authority unavailable; do not silently switch renderer" >&2; exit 1; }
  exec .venv-colosseum/bin/python -u "$@"
elif [ "$ROSE_RENDERER" = xvfb ]; then
  exec xvfb-run -a -s '-screen 0 1280x1024x24' .venv-colosseum/bin/python -u "$@"
else
  echo "Unknown renderer: $ROSE_RENDERER" >&2; exit 1
fi
