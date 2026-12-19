#!/bin/bash
set -euo pipefail
cd /home/buh/rose-paper-dec10
method=$1
child=$2
if [[ -f /grogu/user/buh/outputs/rose-paper-dec10/$method.done ]]; then exit 0; fi
deps=$(squeue -h -j "$child" -o %E)
[[ "$deps" == *"afterok:$SLURM_JOB_ID"* ]]
scontrol update JobId="$child" Dependency="afterok:$SLURM_JOB_ID"
exec bash ops/job.sh policy "$method"
