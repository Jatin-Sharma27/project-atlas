#!/bin/bash
# Live run: one episode on a GPU slice, streamed to a web page on the compute node (port $PORT).
# Started by hpc/live.sh (which also opens the SSH tunnel and the browser). Args are passed to scripts/live.py.
#SBATCH --job-name=atlas-live
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
echo "== LIVE_NODE $(hostname) PORT ${PORT:-8765}"
mapfile -d '' -t A < <(echo "$LIVE_ARGS" | base64 -d)      # the arguments given to hpc/live.sh
"${RUN[@]}" python scripts/live.py --port "${PORT:-8765}" --keep-open 600 "${A[@]}"
