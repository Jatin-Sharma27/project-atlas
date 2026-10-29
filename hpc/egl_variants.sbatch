#!/bin/bash
# Try Habitat EGL device-selection variants on a MIG slice. <=10 min on a 24 GB slice (~0.08 credits).
#SBATCH --job-name=atlas-egl
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
nvidia-smi -L
cat /usr/share/glvnd/egl_vendor.d/*.json
"${RUN[@]}" python scripts/egl_variants.py -v
