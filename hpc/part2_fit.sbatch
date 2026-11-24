#!/bin/bash
# Part 2 new direction: ours+llm+fit = Step 4's 7B words minus words a robot-sized LLM (Qwen2.5-1.5B on CPU, run
# once per task before driving) scores below tau = 0.439 for the task (frozen in data/tasks/00824-Dd4bFSTQ8gi_decomposed_fit.json).
# Same houses, tasks, starts and step limit as hpc/part2_scenes.sbatch, so every episode pairs with ours+llm.
#   HOUSES (env): space-separated scene ids. Held-out: the 6 houses 00827..00880. Development (model chosen on them): 00824 00813.
#SBATCH --job-name=atlas-p2fit
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
set +e
for SCENE in $HOUSES; do
  if [ "$SCENE" = "00824-Dd4bFSTQ8gi" ]; then TF=data/tasks/00824-Dd4bFSTQ8gi_abstract.json; OUT=outputs/part2/step4; else TF="data/tasks/${SCENE}_abstract.json"; OUT="outputs/part2/scenes/$SCENE"; fi
  TASKS=$(python3 -c "import json;print(' '.join(t['id'] for t in json.load(open('$TF'))['tasks'] if t['answers']))")
  "${RUN[@]}" python scripts/run_eval.py --scene "$SCENE" --tasks-file "$TF" \
      --decomposition data/tasks/00824-Dd4bFSTQ8gi_decomposed.json \
      --decomposition-fit data/tasks/00824-Dd4bFSTQ8gi_decomposed_fit.json \
      --targets $TASKS --seeds 0 1 2 --start-offset 10 \
      --rules ours+llm+fit --steps 400 --videos 1 --out "$OUT"
  echo "== fit $SCENE done"
done
