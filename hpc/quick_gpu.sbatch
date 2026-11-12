#!/bin/bash
# Short GPU check: run one python script. <=15 min on a 24 GB slice.
#   sbatch hpc/quick_gpu.sbatch scripts/<script>.py [args]
#SBATCH --job-name=atlas-quick
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
"${RUN[@]}" python "$@"
