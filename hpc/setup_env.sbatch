#!/bin/bash
# Run hpc/setup_env.sh as a CPU-only batch job (no --gres: no GPU credits) instead of on the shared login node.
# Why: pip/conda writes of big libraries to /scratch failed intermittently on the busy login node with
# "[Errno 14] Bad address" (see docs/engineering_log.md, A19), and heavy installs belong in jobs anyway.
#   sbatch hpc/setup_env.sbatch
#SBATCH --job-name=atlas-setup
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
echo "== node $(hostname), local /tmp: $(df -h /tmp | tail -1)"
bash "$SLURM_SUBMIT_DIR/hpc/setup_env.sh"
