#!/bin/bash
# Part 2, Step 4 (one 24 GB slice): the same 8 abstract tasks, now with LLM decomposition.
#   Words: data/tasks/00824-Dd4bFSTQ8gi_decomposed.json (LLaVA-OV 7B text-only, task phrase only, fixed before any run;
#   scripts/decompose_tasks.py). CLIP scores the words (merged into ATLAS's task column), confusers that mean the same
#   as an answer word are dropped (CLIP sim >= 0.95), LLaVA is asked about the objects. Nothing else changes.
#   Same starts as Steps 1 and 3 (offset 10): compares paired with Step 3 (same rule, phrase) and Step 1 (concrete twin).
#   Submit: ssh plaksha 'cd /tmp && sbatch --chdir=$HOME/project-atlas' < hpc/part2_step4.sbatch
#SBATCH --job-name=atlas-p2s4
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
    --decomposition data/tasks/00824-Dd4bFSTQ8gi_decomposed.json \
    --targets rest wash cold meal toilet cook work warm --seeds 0 1 2 --start-offset 10 \
    --rules paper+llm ours+llm --steps 400 --videos 1 --out outputs/part2/step4
echo "== part 2 step 4 done"
