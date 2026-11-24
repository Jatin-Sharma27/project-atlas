#!/bin/bash
# Part 2, Step 3 (one 24 GB slice): where does the UNCHANGED agent fail on abstract tasks?
#   Scene 00824-Dd4bFSTQ8gi; the 8 tasks frozen in Step 2 (data/tasks/00824-Dd4bFSTQ8gi_abstract.json, 24 Nov 2026),
#   answers fixed by HM3D object id; every answer reachable (outputs/part2/step2/reachability.json).
#   Paper's stop rule vs ours, same 3 starts as Step 1 (offset 10), so each task pairs with its concrete twin.
#   No change to agent, prompts, PCA or confuser list: this measures the baseline Steps 4-5 must beat.
#   Submit: ssh plaksha 'cd /tmp && sbatch --chdir=$HOME/project-atlas' < hpc/part2_step3.sbatch
#SBATCH --job-name=atlas-p2s3
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out

export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
set +e
"${RUN[@]}" python scripts/run_eval.py --scene 00824-Dd4bFSTQ8gi \
    --tasks-file data/tasks/00824-Dd4bFSTQ8gi_abstract.json \
    --targets rest wash cold meal toilet cook work warm --seeds 0 1 2 --start-offset 10 \
    --rules paper ours --steps 400 --videos 1 --out outputs/part2/step3
echo "== part 2 step 3 done"
