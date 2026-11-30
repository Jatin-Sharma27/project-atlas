#!/bin/bash
# VLFM port, setup part 2 (login node, CPU, idempotent): habitat-lab/baselines matching habitat-sim 0.3.3, the
# relative paths VLFM's model servers expect, and every weight the offline compute nodes will need.
#   bash hpc/vlfm_setup2.sh      (log appended to /scratch/$USER/vlfm/setup.log)
set -uo pipefail
V=/scratch/$USER/vlfm
exec > >(tee -a "$V/setup.log") 2>&1
echo "=== vlfm_setup2 $(date -Is)"
set +u; source /scratch/$USER/miniforge3/etc/profile.d/conda.sh; conda activate atlas; set -u
source "$V/venv/bin/activate"
SITE="$V/venv/lib/python3.9/site-packages"
pip_stage() {
    local st="/tmp/${USER}_vlfm_stage_$$"; rm -rf "$st"
    pip install --no-cache-dir --no-deps --prefix "$st" "$@" || { rm -rf "$st"; echo "FAILED: $*"; return 1; }
    cp -a "$st/lib/python3.9/site-packages/." "$SITE/"; [ -d "$st/bin" ] && cp -a "$st/bin/." "$V/venv/bin/"; rm -rf "$st"
}
# PyPI names habitat 0.3.3 as 0.3.320250127 (Jan 2025 release, same as habitat-sim 0.3.3)
python -c "import pandas" 2>/dev/null || pip_stage pandas==2.2.3 python-dateutil pytz tzdata   # LAVIS imports pandas
python -c "import habitat_baselines" 2>/dev/null || pip_stage habitat-lab==0.3.320250127 habitat-baselines==0.3.320250127 gym==0.23.1 gym-notices

# VLFM's servers use paths relative to the repo root: data/<weights>, yolov7/, GroundingDINO/
mkdir -p "$V/src/data"
for f in groundingdino_swint_ogc.pth mobile_sam.pt yolov7-e6e.pt; do ln -sfn "$V/weights/$f" "$V/src/data/$f"; done
ln -sfn "$V/yolov7" "$V/src/yolov7"
ln -sfn "$V/GroundingDINO" "$V/src/GroundingDINO"
[ -s "$V/weights/yolov7-e6e.pt" ] || { curl -fL --retry 3 -o "$V/weights/yolov7-e6e.pt.part" \
    https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-e6e.pt && mv -f "$V/weights/yolov7-e6e.pt.part" "$V/weights/yolov7-e6e.pt"; }

# BLIP-2 (LAVIS): cached under $TORCH_HOME/hub/checkpoints/<file> (timm's download_cached_file)
export TORCH_HOME="$V/torch_home"; CK="$TORCH_HOME/hub/checkpoints"; mkdir -p "$CK"
for u in https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained.pth \
         https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth; do
    f="$CK/$(basename "$u")"; [ -s "$f" ] || { curl -fL --retry 3 -o "$f.part" "$u" && mv -f "$f.part" "$f"; }
done
# bert-base-uncased (BLIP-2 Q-Former tokenizer/config, GroundingDINO text encoder) into the HF cache jobs read offline
python - <<'EOF'
from huggingface_hub import snapshot_download
print(snapshot_download("bert-base-uncased", allow_patterns=["*.json", "*.txt", "*.safetensors"]))
EOF
ls -la "$V/weights" "$CK"

cd "$V"
PYTHONPATH="$V/src:$V/yolov7" python - <<'EOF'
import importlib
for m in ["transformers", "timm", "lavis", "groundingdino", "mobile_sam", "frontier_exploration",
          "depth_camera_filtering", "habitat", "habitat_baselines", "vlfm.policy.utils.pointnav_policy",
          "vlfm.policy.habitat_policies"]:
    try:
        mod = importlib.import_module(m); print("OK  ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("FAIL", m, type(e).__name__, str(e)[:300])
EOF
echo "=== setup2 done $(date -Is)"
