#!/bin/bash
# Part 2, more scenes: does "LLM words + our stop rule" hold beyond 00824? One HM3D val scene per job.
#   Scenes: every labelled val scene with a candidate answer for all 8 tasks (rule fixed before any run; 6 scenes).
#   Answers frozen per scene in data/tasks/<scene>_abstract.json. LLM words: the SAME file as Step 4 (the LLM saw
#   only the phrase, never a scene). Variants: paper (phrase), ours (phrase), ours+llm. paper+llm left out: on 00824
#   it matched paper exactly (A64). 8 tasks x 3 starts x 3 variants = 72 episodes.
#   Submit: ssh plaksha "cd /tmp && sbatch --chdir=\$HOME/project-atlas --export=ALL,SCENE=<scene> -J p2-<id>" < hpc/part2_scenes.sbatch
#SBATCH --job-name=atlas-p2sc
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x-%j.out

export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
set +e
TASKS=$(python3 -c "import json;print(' '.join(t['id'] for t in json.load(open('data/tasks/${SCENE}_abstract.json'))['tasks'] if t['answers']))")
"${RUN[@]}" python scripts/run_eval.py --scene "$SCENE" \
    --tasks-file "data/tasks/${SCENE}_abstract.json" \
    --decomposition data/tasks/00824-Dd4bFSTQ8gi_decomposed.json \
    --targets $TASKS --seeds 0 1 2 --start-offset 10 \
    --rules paper ours ours+llm --steps 400 --videos 1 --out "outputs/part2/scenes/$SCENE"
echo "== part 2 scenes $SCENE done"
