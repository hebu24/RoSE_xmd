#!/bin/bash
set -euo pipefail
umask 077
cd /home/hebu/code/RoSE_xmd
ops=tmp/grogu_paper
exec 9>"$ops/patrol.lock"
if [[ -n "${ROSE_EVENT_FILE:-}" ]]; then
    flock -w 9000 9 || exit 75
else
    flock -n 9 || exit 0
fi
snapshot="$ops/snapshot.new"
date --iso-8601=seconds > "$snapshot"
if python3 "$ops/connection.py"; then
    ssh -S /tmp/rose-dec10-%C -o BatchMode=yes grogu 'squeue -u buh -h -o "%i|%j|%P|%t|%M|%R" | awk -F"|" '\''$2 ~ /^rose-(paper|ms|repair)-/'\''; sacct -X -S now-12hours -u buh -nP -o JobIDRaw,JobName%50,Partition,State,ExitCode,Elapsed,NodeList | awk -F"|" '\''$2 ~ /^rose-(paper|ms|repair)-/'\''; df -h /grogu/user/buh; ls -lt /grogu/user/buh/outputs/rose-paper-dec10/logs | head -28' >> "$snapshot" || echo 'Grogu inspection failed' >> "$snapshot"
else
    echo 'Grogu SSH authentication failed' >> "$snapshot"
fi
mv "$snapshot" "$ops/snapshot.txt"
if [[ "${1:-}" == --snapshot ]]; then exit 0; fi
mkdir -p "$ops/patrols"
{
    cat "$ops/patrol.md"
    if [[ -n "${ROSE_EVENT_FILE:-}" ]]; then
        printf '\n本次由以下 Grogu 作业事件触发。先核查作业、已有接力和已处理记录，按原计划继续。\n'
        cat "$ROSE_EVENT_FILE"
    fi
} | /home/hebu/.local/bin/codex exec --ephemeral -C "$PWD" -s danger-full-access --color never -o "$ops/patrols/latest.new" -
mv "$ops/patrols/latest.new" "$ops/patrols/latest.md"
