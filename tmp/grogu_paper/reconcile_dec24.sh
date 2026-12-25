#!/bin/bash
set -eu
cd /home/hebu/code/RoSE_xmd/tmp/grogu_paper
sock=/tmp/rose-reconcile-dec24-%C
if ! timeout 8 ssh -S "$sock" -o BatchMode=yes grogu true 2>/dev/null; then
    sed "s@/tmp/rose-dec10-%C@$sock@" connection.py | timeout 40 python3
fi
timeout 120 ssh -S "$sock" grogu 'python3 -u -' <reconcile_dec24.py
