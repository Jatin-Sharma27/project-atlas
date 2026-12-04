#!/bin/bash
# A98 diagnostic: why one class takes most of ATLAS's map on Replica. Re-maps room0 + office0 (no video) and scores
# 512-d vs 24-d features on identical points, all vs GT-present vocabulary, with vs without the background row.
#   sbatch hpc/replica_diag.sbatch
#SBATCH --job-name=atlas-replica-diag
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
S=(${SCENES:-room0 office0})
"${RUN[@]}" python scripts/eval_replica.py --scene "${S[0]}" --max-frames 60 --video-every 0 --diag-every 5 \
  --out outputs/replica_diag_smoke/"${S[0]}" || { echo "== smoke FAILED"; exit 1; }
echo "== smoke ok"
for s in "${S[@]}"; do
  "${RUN[@]}" python scripts/eval_replica.py --scene "$s" --video-every 0 --diag-every 5 --out outputs/replica_diag/"$s" \
    || echo "== $s FAILED"
done
echo "== replica diag done"
