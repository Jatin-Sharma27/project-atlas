#!/bin/bash
# Official HM3D ObjectNav v2 val episodes, paper's stop rule vs ours (scripts/run_objectnav.py).
# --export: HOUSES (space-separated; all run in parallel on the one GPU slice), LP (navmesh | atlas local planner),
#           LIMIT (episodes per house, evenly spaced; 0 = all), VIDEOS, OUTROOT, QUANT (fp16 | 4bit = upstream).
#SBATCH --job-name=atlas-objnav
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
set +e
for SCENE in $HOUSES; do
  "${RUN[@]}" python scripts/run_objectnav.py --scene "$SCENE" --rules paper ours --steps 500 \
      --limit "${LIMIT:-0}" --videos "${VIDEOS:-2}" --local-planner "${LP:-navmesh}" --vlm-quant "${QUANT:-fp16}" \
      --out "${OUTROOT:-outputs/objectnav}/$SCENE" > "logs/objnav-${SLURM_JOB_ID}-${SCENE}.log" 2>&1 &
done
wait
grep -h "stop-check model\|official success\|CRASHED\|Error" logs/objnav-${SLURM_JOB_ID}-*.log | tail -100
echo "== objectnav done"
