#!/bin/bash
# A100: does a better PCA recover ATLAS's Replica segmentation? (1) feature-level test of 6 bases on room0 + office0,
# (2) re-map both scenes with the cross-scene 24-d basis (fit on the other scene; chosen before any result).
#   sbatch hpc/replica_pca.sbatch
#SBATCH --job-name=atlas-replica-pca
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:40:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
# MAP_ONLY=1: skip the feature test (job 19672 finished it, then was preempted during the re-maps)
if [ -z "$MAP_ONLY" ]; then
  "${RUN[@]}" python scripts/replica_pca_test.py --max-frames 20 --out outputs/replica_pca_smoke || { echo "== smoke FAILED"; exit 1; }
  echo "== smoke ok"
  "${RUN[@]}" python scripts/replica_pca_test.py --every 5 --out outputs/replica_pca || { echo "== pca test FAILED"; exit 1; }
fi
"${RUN[@]}" python scripts/eval_replica.py --scene room0 --video-every 0 --pca models/pca_replica_from_office0_24.pt \
  --out outputs/replica_pca_map/room0 || echo "== room0 FAILED"
"${RUN[@]}" python scripts/eval_replica.py --scene office0 --video-every 0 --pca models/pca_replica_from_room0_24.pt \
  --out outputs/replica_pca_map/office0 || echo "== office0 FAILED"
echo "== replica pca done"
