#!/bin/bash
# One demo episode -> outputs/demos/*.mp4 (+ .json stats, _final.jpg). Arguments go to scripts/run_episode.py:
#   sbatch hpc/run_episode.sbatch --scene apartment_1 --task sofa
# <=40 min on a 24 GB slice (most episodes take a few minutes).
#SBATCH --job-name=atlas-episode
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
"${RUN[@]}" python scripts/run_episode.py "$@"
