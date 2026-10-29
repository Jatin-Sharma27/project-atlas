#!/bin/bash
# GPU time used this month by $USER (course QoS budget: 30 h/month). Run on the login node: bash hpc/gpu_usage.sh
# Lists each job and totals GPU-hours (elapsed time x GPUs allocated).
start="$(date +%Y-%m-01)"
echo "Jobs since $start:"
sacct -X -u "$USER" -S "$start" --format=JobID,JobName%16,Partition,AllocTRES%45,Elapsed,State
sacct -X -n -P -u "$USER" -S "$start" -o ElapsedRaw,AllocTRES | awk -F'|' '
    { n = 0; if (match($2, /gres\/gpu[^=]*=[0-9]+/)) { s = substr($2, RSTART, RLENGTH); sub(/.*=/, "", s); n = s } ; h += $1 / 3600 * n }
    END { printf "\nGPU-hours used this month: %.2f of 30\n", h }'
