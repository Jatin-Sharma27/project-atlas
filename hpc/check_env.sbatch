#!/bin/bash
# Full environment check (torch, rasterizer, Habitat EGL render, CLIP-DINOiser) on one 24 GB slice.
# Cost: <=15 min (~0.13 credits). Submit from the project dir:   sbatch hpc/check_env.sbatch
#SBATCH --job-name=atlas-check
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
"${RUN[@]}" python scripts/check_env.py
