#!/bin/bash
# Round 7 (one 24 GB slice): is our stop rule's gain real, or luck in one house?
#   Two more labelled houses: ReplicaCAD apartment layouts apt_0 and apt_3 (same building, different furniture
#   arrangement; ground truth from the scene file itself, A55). Paper's rule vs ours, 6 targets x 3 starts each.
#   Targets fixed before the run: tv (wall TV only; the desk monitor and the set-top box are not TVs), sofa, chair,
#   plant, table, bike. Unchanged agent (no tuning on these scenes).
#SBATCH --job-name=atlas-r7
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
set +e    # one failing scene must not cancel the other
PY=("${RUN[@]}" python)
TARGETS=(tv sofa chair plant table bike)

echo "== [1/2] ReplicaCAD apt_0: paper vs ours"
"${PY[@]}" scripts/run_eval.py --scene apt_0 --targets "${TARGETS[@]}" --seeds 0 1 2 --rules paper ours \
    --steps 400 --videos 1 --start-offset 10 --out outputs/round7/apt_0

echo "== [2/2] ReplicaCAD apt_3: paper vs ours"
"${PY[@]}" scripts/run_eval.py --scene apt_3 --targets "${TARGETS[@]}" --seeds 0 1 2 --rules paper ours \
    --steps 400 --videos 1 --start-offset 20 --out outputs/round7/apt_3
echo "== round 7 done"
