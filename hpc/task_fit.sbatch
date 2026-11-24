#!/bin/bash
# Part 2 new direction, offline check on CPU only (no GPU hours): decomposition + task-fit scoring with robot-sized
# language models (scripts/task_fit.py). bf16 on CPU; the 7B needs ~16 GB RAM.
#SBATCH --job-name=atlas-taskfit
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
"${RUN[@]}" python scripts/task_fit.py --models 1.5b 0.5b 3b 7b
echo "== taskfit done"
