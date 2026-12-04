#!/bin/bash
# A101c: which set_task call degrades the map? room0, 300 frames, no video: set_task at frame 0 only (as navigation)
# vs only from frame 60; plus a GPU check of image features before/after the vocabulary rebuild.
#SBATCH --job-name=atlas-replica-a101c
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
"${RUN[@]}" python scripts/a101_gpu_probe.py --scene room0 || echo "== gpu probe FAILED"
O=outputs/replica_a101
A="--scene room0 --max-frames 300 --video-every 0"
"${RUN[@]}" python scripts/eval_replica.py $A --task-switch first --out $O/switch_first || echo "== first FAILED"
"${RUN[@]}" python scripts/eval_replica.py $A --task-switch late --out $O/switch_late || echo "== late FAILED"
echo "== a101c done"
