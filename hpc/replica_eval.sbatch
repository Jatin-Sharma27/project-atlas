#!/bin/bash
# A98: ATLAS's map on Replica, scored with HOV-SG's Table I protocol (scripts/eval_replica.py). Smoke test first.
#   sbatch --export=ALL,SCENES="room0 office0" hpc/replica_eval.sbatch
#SBATCH --job-name=atlas-replica
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
S=(${SCENES:-room0 office0})
"${RUN[@]}" python scripts/eval_replica.py --scene "${S[0]}" --max-frames 60 --out outputs/replica_smoke/"${S[0]}" || { echo "== smoke FAILED"; exit 1; }
echo "== smoke ok"
for s in "${S[@]}"; do
  "${RUN[@]}" python scripts/eval_replica.py --scene "$s" --out outputs/replica/"$s" || echo "== $s FAILED"
done
echo "== replica done"
