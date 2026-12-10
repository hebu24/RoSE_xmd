#!/bin/bash
set -euo pipefail
cd /home/buh/RoSE_xmd
exec /grogu/user/buh/envs/rose-libero1000/bin/python tmp/libero1000_20261111/launch.py "$@"
