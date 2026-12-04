#!/bin/bash
# A101: does the video path change ATLAS's map? room0, 300 frames, three runs differing in one thing each:
#   plain (no video, no task switch) | render (video, no task switch) | switch (task switch, no video)
#SBATCH --job-name=atlas-replica-a101
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
O=outputs/replica_a101
"${RUN[@]}" python scripts/eval_replica.py --scene room0 --max-frames 300 --video-every 0 --task-switch off --out $O/plain || echo "== plain FAILED"
"${RUN[@]}" python scripts/eval_replica.py --scene room0 --max-frames 300 --video-every 4 --task-switch off --out $O/render || echo "== render FAILED"
"${RUN[@]}" python scripts/eval_replica.py --scene room0 --max-frames 300 --video-every 0 --task-switch on --out $O/switch || echo "== switch FAILED"
echo "== a101 done"
