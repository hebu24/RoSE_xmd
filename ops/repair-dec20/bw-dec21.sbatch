#!/bin/bash
set -u
method=$1
work=/grogu/user/buh/outputs/rose-paper-dec10/repair-dec20
root=/home/buh/rose-paper-dec10
umask 077
if [[ "$method" == ip_refmix ]]; then
    until [[ -s "$work/ip_random.done.json" ]]; do sleep 30; done
else
    until [[ -f "$work/start-$SLURM_JOB_ID" ]]; do sleep 5; done
fi
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --job-name="rose-repair-$method" /bin/bash "$root/ops/repair-dec20/run.sh" "$method"
printf 'Training step for %s exited with status %s\n' "$method" "$?"
exec sleep infinity
