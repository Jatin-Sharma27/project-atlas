#!/bin/bash
# Round 4 evaluation batch (paper vs ours). Arguments go to scripts/run_eval.py. <=3 h on a 24 GB slice.
#   sbatch hpc/eval.sbatch --targets tv sofa --seeds 0 1 2 --videos 1 --out outputs/round4/eval
#SBATCH --job-name=atlas-eval
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
"${RUN[@]}" python scripts/run_eval.py "$@"
