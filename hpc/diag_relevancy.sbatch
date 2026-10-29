#!/bin/bash
# Diagnose low CLIP-DINOiser relevancy on the saved check frame. <=10 min on a 24 GB slice.
#SBATCH --job-name=atlas-reldiag
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
"${RUN[@]}" python scripts/diag_relevancy.py outputs/check_env/check_env_frame.png outputs/diag_relevancy
