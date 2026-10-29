#!/bin/bash
# Refit the language-feature PCA on rendered Habitat frames and compare with the released basis.
# <=25 min on a 24 GB slice (~0.2 credits).
#SBATCH --job-name=atlas-pca
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
"${RUN[@]}" python scripts/fit_pca.py "$@"
