#!/bin/bash
# VLFM baseline (Yokoyama et al., ICRA 2024) ported to this cluster: CPU-only setup, idempotent, run on the login node.
#
# Why a port: VLFM pins torch 1.12.1+cu113 and habitat 0.2.4; the cluster's Blackwell/H200 GPUs need CUDA 12.x.
# So VLFM runs on top of our `atlas` env (torch 2.7.1+cu128, habitat-sim 0.3.3) in a separate venv that only ADDS
# packages; the shared `atlas` env is never modified (another session's jobs use it).
#
#   bash hpc/vlfm_setup.sh            # from $HOME/project-atlas on the login node; log in /scratch/$USER/vlfm/setup.log
set -uo pipefail
V=/scratch/$USER/vlfm
mkdir -p "$V/weights"
exec > >(tee -a "$V/setup.log") 2>&1
echo "=== vlfm_setup $(date -Is)"

# Runs on the LOGIN node: compute nodes have no internet (checked 25 Nov, job 17029); /scratch is mounted here again.
set +u   # conda's nvcc activate hook reads unset variables
source /scratch/$USER/miniforge3/etc/profile.d/conda.sh
conda activate atlas
set -u
cd "$V"

# --- sources (pinned where VLFM pins them) ---
[ -d src ] || git clone https://github.com/bdaiinstitute/vlfm.git src
[ -d yolov7 ] || git clone https://github.com/WongKinYiu/yolov7.git yolov7
if [ ! -d GroundingDINO ]; then
    git clone https://github.com/IDEA-Research/GroundingDINO.git && git -C GroundingDINO checkout eeba084341aaa454ce13cb32fa7fd9282fc73a67
fi
echo "vlfm commit: $(git -C src rev-parse HEAD)"

# --- venv on top of atlas: inherits torch 2.7 / habitat-sim 0.3.3, adds VLFM's extras only ---
[ -x venv/bin/python ] || python -m venv --system-site-packages venv
source venv/bin/activate
SITE="$V/venv/lib/python3.9/site-packages"

# Lustre Errno-14 workaround (A19): install to node-local disk, then cp into the venv.
pip_stage() {
    local st="/tmp/${USER}_vlfm_stage_$$"
    rm -rf "$st"
    pip install --no-cache-dir --no-deps --prefix "$st" "$@" || { rm -rf "$st"; echo "FAILED: $*"; return 1; }
    cp -a "$st/lib/python3.9/site-packages/." "$SITE/"
    [ -d "$st/bin" ] && cp -a "$st/bin/." "$V/venv/bin/"
    rm -rf "$st"
}

# Versions VLFM pins for BLIP-2 (LAVIS breaks on newer transformers); they shadow atlas's copies inside this venv only.
pip_stage transformers==4.26.0 tokenizers==0.13.3 timm==0.4.12
pip_stage salesforce-lavis==1.0.2
# LAVIS / GroundingDINO / YOLOv7 runtime deps (no torch upgrades: --no-deps everywhere)
pip_stage contexttimer fairscale==0.4.4 iopath portalocker webdataset braceexpand einops pycocotools \
          supervision==0.6.0 "ftfy" regex flask seaborn
pip_stage "git+https://github.com/naokiyokoyama/frontier_exploration.git"
pip_stage "git+https://github.com/naokiyokoyama/depth_camera_filtering"
pip_stage "git+https://github.com/ChaoningZhang/MobileSAM.git"
# GroundingDINO without compiling its CUDA op: it falls back to the PyTorch deformable attention (runs on GPU).
pip_stage --no-build-isolation ./GroundingDINO
# habitat-lab / habitat-baselines matching habitat-sim 0.3.3 (pure Python), for VLFM's PointNav policy class
pip_stage habitat-lab==0.3.3 habitat-baselines==0.3.3 gym==0.23.1 gym-notices

# --- weights (VLFM README: data/ directory) ---
cd "$V/weights"
dl() { [ -s "$2" ] || curl -fL --retry 3 -o "$2.part" "$1" && mv -f "$2.part" "$2" 2>/dev/null; ls -la "$2"; }
dl https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth groundingdino_swint_ogc.pth
dl https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt mobile_sam.pt
dl https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-e6e.pt yolov7-e6e.pt
cp -n "$V/src/data/pointnav_weights.pth" . 2>/dev/null; ls -la pointnav_weights.pth

# --- import check (CPU) ---
cd "$V"
PYTHONPATH="$V/src:$V/yolov7" python - <<'EOF'
import importlib, torch
print("torch", torch.__version__)
for m in ["transformers", "timm", "lavis", "groundingdino", "mobile_sam", "frontier_exploration",
          "depth_camera_filtering", "habitat", "habitat_baselines", "vlfm.policy.utils.pointnav_policy",
          "vlfm.policy.itm_policy"]:
    try:
        mod = importlib.import_module(m); print("OK  ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("FAIL", m, type(e).__name__, str(e)[:200])
EOF
echo "=== done $(date -Is)"
