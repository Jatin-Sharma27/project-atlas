#!/bin/bash
# Table 6 on the paper's stated data source: HOV-SG's recorded 00824 poses (2,253 frames), 1080x720 -> 320x240.
#SBATCH --job-name=atlas-t6hovsg
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
"${RUN[@]}" python scripts/reproduce_atlas.py --parts table6 time --trajectory hovsg --max-frames 3000 --out outputs/repro_hovsg
echo "== t6 hovsg done"
