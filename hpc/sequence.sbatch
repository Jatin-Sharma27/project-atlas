#!/bin/bash
# Part 2: one map, many tasks (reuse vs scratch). Arguments go to scripts/run_sequence.py. <=3 h on a 24 GB slice.
#SBATCH --job-name=atlas-seq
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
"${RUN[@]}" python scripts/run_sequence.py "$@"
