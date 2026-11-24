#!/bin/bash
# Re-run Fig. 12 only (render of the most relevant region), on a map without submaps (first run rendered empty: A67).
#SBATCH --job-name=atlas-fig12
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
"${RUN[@]}" python scripts/reproduce_atlas.py --parts fig12 --out outputs/repro
echo "== fig12 done"
