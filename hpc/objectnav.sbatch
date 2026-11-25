#!/bin/bash
# Official HM3D ObjectNav v2 val episodes, paper's stop rule vs ours (scripts/run_objectnav.py).
# --export: HOUSES (space-separated), LP (navmesh | atlas local planner), LIMIT, VIDEOS, OUTROOT.
#SBATCH --job-name=atlas-objnav
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
set +e
for SCENE in $HOUSES; do
  "${RUN[@]}" python scripts/run_objectnav.py --scene "$SCENE" --rules paper ours --steps 500 \
      --limit "${LIMIT:-0}" --videos "${VIDEOS:-2}" --local-planner "${LP:-navmesh}" \
      --out "${OUTROOT:-outputs/objectnav}/$SCENE"
done
echo "== objectnav done"
