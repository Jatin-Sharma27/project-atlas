#!/bin/bash
# Official HM3D ObjectNav v2 val episodes, paper's stop rule vs ours (scripts/run_objectnav.py).
# --export: HOUSES (space-separated; all run in parallel on the one GPU slice), LP (navmesh | atlas local planner),
#           RULES (default "paper ours"; paperfinal = ablation), EXTRA (more run_objectnav.py flags),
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
# SEQ=1: one house at a time (two houses sharing a 24 GB slice ran out of GPU memory on long episodes, A80)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for SCENE in $HOUSES; do
  "${RUN[@]}" python scripts/run_objectnav.py --scene "$SCENE" --rules ${RULES:-paper ours} --steps 500 ${EXTRA:-} \
      --limit "${LIMIT:-0}" --videos "${VIDEOS:-2}" --local-planner "${LP:-navmesh}" --vlm-quant "${QUANT:-fp16}" \
      --out "${OUTROOT:-outputs/objectnav}/$SCENE" > "logs/objnav-${SLURM_JOB_ID}-${SCENE}.log" 2>&1 &
  [ "${SEQ:-0}" = "1" ] && wait
done
wait
grep -h "stop-check model\|official success\|CRASHED\|Error" logs/objnav-${SLURM_JOB_ID}-*.log | tail -100
echo "== objectnav done"
