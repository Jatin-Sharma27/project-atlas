#!/bin/bash
# CPU-only job (no --gres: no GPU credits) for rendering / labeling / video tools. <=30 min.
#   sbatch hpc/cpu_job.sbatch scripts/<script>.py [args]
#SBATCH --job-name=atlas-cpu
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
"${RUN[@]}" python "$@"
