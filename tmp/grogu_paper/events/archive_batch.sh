#!/bin/bash
set -eu
cd /home/hebu/code/RoSE_xmd
python3 tmp/grogu_paper/connection.py
python3 tmp/grogu_paper/events/finished_archive.py
if ssh -S /tmp/rose-dec10-%C grogu 'cd /grogu/user/buh/outputs/rose-paper-dec10/repair-dec20 || exit 2
for m in dp dit stc ip_random ip_refmix; do test -s "$m.done.json" || exit 1; done'; then
    systemctl --user disable --now rose-repair-dec20-space-archive.timer
else
    status=$?
    if [[ $status != 1 ]]; then exit "$status"; fi
    exec python3 tmp/grogu_paper/events/space_archive.py
fi
