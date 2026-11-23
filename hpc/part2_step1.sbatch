#!/bin/bash
# Part 2, Step 1 (one 24 GB slice): does the Part 1 port behave sanely on HM3D, before anything new is added?
#   Scene 00824-Dd4bFSTQ8gi, the HM3D scene the ATLAS paper used (its Table 6, GPU memory). Labels: Step 0 (A61).
#   Targets fixed before the run (23 Nov 2026), each present in the house: sofa (HM3D "couch", 3), bed (3),
#   toilet (2), sink (3), refrigerator (1), dining table (1). Paper's stop rule vs ours, 3 starts each, same
#   design as Round 7; agent and PCA unchanged (no tuning on HM3D).
#   History (A62): job 15906 left out --start-offset (seeds 0 and 1 got the same start, A51) and its "target in view"
#   check used one centre point inside each object, so diagnostics were wrong (success / SPL were not affected).
#   Kept as outputs/part2/step1_run1_visbug. This version: exact visibility from HM3D object ids, offset 10.
#   Submitted from the login node with --chdir while it lacks the shared file system (A59):
#     ssh plaksha 'cd /tmp && sbatch --chdir=$HOME/project-atlas' < hpc/part2_step1.sbatch
#SBATCH --job-name=atlas-p2s1
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
set +e
"${RUN[@]}" python scripts/run_eval.py --scene 00824-Dd4bFSTQ8gi \
    --targets sofa bed toilet sink refrigerator "dining table" --seeds 0 1 2 --start-offset 10 \
    --rules paper ours --steps 400 --videos 1 --out outputs/part2/step1
echo "== part 2 step 1 done"
