#!/bin/bash
# A101b: seed sensitivity vs a real set_task effect. room0, 300 frames, no video.
#SBATCH --job-name=atlas-replica-a101b
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
O=outputs/replica_a101
A="--scene room0 --max-frames 300 --video-every 0"
"${RUN[@]}" python scripts/eval_replica.py $A --task-switch on --protect-rng --out $O/switch_protected || echo "== switch_protected FAILED"
for s in 1 2 3; do
  "${RUN[@]}" python scripts/eval_replica.py $A --task-switch off --seed $s --out $O/plain_seed$s || echo "== seed $s FAILED"
done
echo "== a101b done"
