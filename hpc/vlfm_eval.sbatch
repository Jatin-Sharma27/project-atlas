#!/bin/bash
# VLFM (ported, see scripts/run_vlfm.py) on the official HM3D ObjectNav v2 val episodes used by hpc/objectnav.sbatch.
# Starts VLFM's four model servers (GroundingDINO, BLIP-2 ITM, MobileSAM, YOLOv7) on this job's GPU slice, then runs
# the policy. --export: HOUSES (space-separated scene folders), LIMIT (episodes per house, 0 = all), OUTROOT,
# EXTRA (more run_vlfm.py flags, e.g. EXTRA="--check ours" for plan item 2).
# Smoke test: sbatch --time=00:15:00 --export=ALL,HOUSES=00824-Dd4bFSTQ8gi,LIMIT=2 hpc/vlfm_eval.sbatch
#SBATCH --job-name=atlas-vlfm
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
source hpc/common.sh                                   # activates the shared atlas env (read-only) and sets RUN
V="$SHARED_SCRATCH/vlfm"                                # jatin's install; a second account reads it (setfacl rX, 25 Nov)
set +u; source "$V/venv/bin/activate"; set -u          # VLFM's extra packages, layered on atlas
export VLFM_DIR="$V/src" TORCH_HOME="$V/torch_home" PYTHONPATH="$V/src:$V/yolov7:$SLURM_SUBMIT_DIR"
export MOBILE_SAM_CHECKPOINT=data/mobile_sam.pt GROUNDING_DINO_WEIGHTS=data/groundingdino_swint_ogc.pth \
       GROUNDING_DINO_CONFIG=GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py CLASSES_PATH=vlfm/vlm/classes.txt
# torch >= 2.6 loads checkpoints with weights_only=True; YOLOv7's official release file pickles its model class.
# The four weight files are the projects' own GitHub/Google releases (hpc/vlfm_setup*.sh), so full loading is allowed.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
BASE=$(( 20000 + (${SLURM_JOB_ID:-0} % 1000) * 10 ))   # per-job ports, in case another job shares the node
export GROUNDING_DINO_PORT=$((BASE+1)) BLIP2ITM_PORT=$((BASE+2)) SAM_PORT=$((BASE+3)) YOLOV7_PORT=$((BASE+4))

mkdir -p "$TMPDIR/servers"
( cd "$V/src"
  # staggered: in job 17042 GroundingDINO, started at the same instant as the others, got "No CUDA GPUs are available"
  python -c "import torch; print('CUDA visible to servers:', torch.cuda.is_available(), torch.cuda.device_count())"
  python -m vlfm.vlm.grounding_dino --port "$GROUNDING_DINO_PORT" > "$TMPDIR/servers/gdino.log" 2>&1 & sleep 20
  python -m vlfm.vlm.blip2itm --port "$BLIP2ITM_PORT" > "$TMPDIR/servers/blip2itm.log" 2>&1 & sleep 20
  python -m vlfm.vlm.sam --port "$SAM_PORT" > "$TMPDIR/servers/sam.log" 2>&1 & sleep 10
  python -m vlfm.vlm.yolov7 --port "$YOLOV7_PORT" > "$TMPDIR/servers/yolov7.log" 2>&1 & )
trap 'pkill -u "$USER" -f "vlfm.vlm.(grounding_dino|blip2itm|sam|yolov7) --port ($GROUNDING_DINO_PORT|$BLIP2ITM_PORT|$SAM_PORT|$YOLOV7_PORT)"; mkdir -p logs; cp -r "$TMPDIR/servers" "logs/vlfm-servers-${SLURM_JOB_ID:-manual}" 2>/dev/null; rm -rf "$TMPDIR"' EXIT

echo "== waiting for the model servers (ports $BASE+1..4)"
for i in $(seq 1 60); do
    up=0
    for pt in $GROUNDING_DINO_PORT $BLIP2ITM_PORT $SAM_PORT $YOLOV7_PORT; do
        python -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(s.connect_ex(('127.0.0.1',$pt)))" && up=$((up+1))
    done
    [ "$up" -eq 4 ] && break
    sleep 10
done
echo "== servers up: $up/4 after $((i*10)) s"; nvidia-smi --query-gpu=memory.used --format=csv || true
if [ "$up" -ne 4 ]; then tail -n 30 "$TMPDIR"/servers/*.log; exit 1; fi

set +e
for SCENE in $HOUSES; do
  "${RUN[@]}" python scripts/run_vlfm.py --scene "$SCENE" --steps "${STEPS:-500}" --limit "${LIMIT:-0}" \
      --out "${OUTROOT:-outputs/vlfm}/$SCENE" ${EXTRA:-}
done
nvidia-smi --query-gpu=memory.used --format=csv || true
echo "== vlfm done"
