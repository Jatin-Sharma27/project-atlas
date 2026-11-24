#!/bin/bash
# Reproduce every simulatable ATLAS result on HM3D 00824 (scripts/reproduce_atlas.py). Smoke test first (80 frames).
#SBATCH --job-name=atlas-repro
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
"${RUN[@]}" python scripts/reproduce_atlas.py --max-frames 80 --waypoints 3 --out outputs/repro_smoke || { echo "== smoke FAILED"; exit 1; }
echo "== smoke ok"
"${RUN[@]}" python scripts/reproduce_atlas.py --out outputs/repro
echo "== repro done"
