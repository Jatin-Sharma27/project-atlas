#!/bin/bash
# LLM step under the robot's CPU budget (12 threads, no GPU): scripts/robot_llm_budget.py
#SBATCH --job-name=atlas-llmbudget
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --cpus-per-task=12
#SBATCH --mem=40G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
"${RUN[@]}" python scripts/robot_llm_budget.py --threads 12
