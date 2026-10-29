#!/bin/bash
# Same scratch write test on a compute node. CPU only (no --gres): no GPU credits. ~2 min.
#SBATCH --job-name=atlas-fsdiag
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
bash "$SLURM_SUBMIT_DIR/hpc/diag_fs.sh"
