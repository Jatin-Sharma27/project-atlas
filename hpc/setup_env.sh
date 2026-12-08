#!/bin/bash
# One-time environment setup for Project Atlas on the HPC cluster.
# Run as a CPU-only batch job (no GPU credits):   sbatch hpc/setup_env.sbatch
# Safe to re-run: finished steps are skipped.
# No `set -u`: conda's activation hooks (e.g. cuda-nvcc's) read unset variables like NVCC_PREPEND_FLAGS.
set -eo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRATCH_DIR="/scratch/$USER"
# On scratch, not /home: /home allows only ~90k files and a torch+habitat env has more than that.
# Scratch can be purged; if the env disappears, just re-run this script.
CONDA_DIR="$SCRATCH_DIR/miniforge3"
ENV_NAME="atlas"
HABITAT_VERSION="0.3.3"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"   # CUDA 12.8: covers Ada (8.9), Hopper (9.0), Blackwell (12.0)
# Model weights: a few large files (~2.5 GB) -> /home is fine for size and file count.
export HF_HOME="$HOME/.cache/huggingface"

source "$PROJECT_DIR/hpc/lustre_safe.sh"   # pip_local / copy_tree_local (Errno 14 workaround)

echo "== Project: $PROJECT_DIR"
echo "== Home quota (code, results, model weights; the env lives on scratch)"
lfs quota -u "$USER" /home || true
mkdir -p "$SCRATCH_DIR/atlas_data" "$PROJECT_DIR/logs"

# --- 1. Miniforge (conda-forge only) -------------------------------------------------
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    echo "== Installing Miniforge to $CONDA_DIR"
    curl -fsSL -o /tmp/miniforge_$USER.sh \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash /tmp/miniforge_$USER.sh -b -p "$CONDA_DIR"
    "$CONDA_DIR/bin/conda" config --set auto_activate_base false   # don't touch the login shell
    rm -f /tmp/miniforge_$USER.sh
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"
# conda extracts packages in this cache; keep it on local disk (extracting onto Lustre hit Errno 14).
export CONDA_PKGS_DIRS="/tmp/${USER}_conda_pkgs"
mkdir -p "$CONDA_PKGS_DIRS"
trap 'rm -rf "$CONDA_PKGS_DIRS" "$LOCAL_STAGE"' EXIT

# --- 2. Conda env with headless Habitat-Sim + CUDA 12.8 compiler -----------------------
if ! conda env list | grep -qE "^$ENV_NAME\s"; then
    echo "== Creating env '$ENV_NAME' (python 3.9 + habitat-sim $HABITAT_VERSION headless)"
    conda create -y -n "$ENV_NAME" -c conda-forge -c aihabitat \
        python=3.9 cmake git-lfs "habitat-sim=$HABITAT_VERSION" headless
fi
conda activate "$ENV_NAME"

if [ ! -x "$CONDA_PREFIX/bin/nvcc" ]; then
    echo "== Installing CUDA 12.8 compiler + headers into the env (for building the rasterizers)"
    conda install -y -c "nvidia/label/cuda-12.8.1" cuda-nvcc cuda-cudart-dev cuda-cccl
fi
command -v git-lfs >/dev/null || conda install -y -c conda-forge git-lfs

# --- 3. PyTorch (CUDA 12.8 wheels) and Python deps, staged on local disk ---------------
if ! python -c "import torch, torchvision" 2>/dev/null; then
    echo "== Installing PyTorch 2.7.1 (cu128)"
    pip uninstall -y torch torchvision >/dev/null 2>&1 || true   # clear any half-written earlier attempt
    pip_local torch==2.7.1 torchvision==0.22.1 --index-url "$TORCH_INDEX"
fi
python -c "import torch; print('== torch', torch.__version__, 'cuda', torch.version.cuda)"
echo "== Installing Python requirements"
pip_local -r "$PROJECT_DIR/requirements-hpc.txt"

# --- 4. Third-party sources ATLAS depends on (were git submodules upstream) ------------
TP="$PROJECT_DIR/third_party"
clone() {  # clone <url> <dir>
    [ -d "$2/.git" ] || git clone --recursive "$1" "$2"
}
clone https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth.git "$TP/diff-gaussian-rasterization-w-depth"
clone https://github.com/ongdexter/diff-gaussian-rasterization-multi.git        "$TP/diff-gaussian-rasterization-multi"
clone https://github.com/ongdexter/clip_dinoiser.git                             "$TP/atlas/clip_dinoiser"

bash "$PROJECT_DIR/hpc/patch_third_party.sh"   # torch>=2.6 load fix, <cstdint> for newer GCC

# --- 5. Model weights (cached once; jobs run with HF_HUB_OFFLINE=1) --------------------
echo "== Caching model weights in $HF_HOME"
python - <<'EOF'
import open_clip
open_clip.create_model_from_pretrained("ViT-B-16", pretrained="laion2b_s34b_b88k")  # MaskCLIP backbone (configs/maskclip.yaml)
from huggingface_hub import snapshot_download
# VLM for task termination (as in the paper). Only the PyTorch weights + configs/tokenizer (~1.7 GB):
# the repo also holds ~17 GB of ONNX variants, which overflowed the 9 GB home quota on the first try.
snapshot_download("llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
                  allow_patterns=["*.json", "*.txt", "model.safetensors"])
print("weights cached")
EOF

# --- 6. Habitat's small public test scenes (no account needed), staged locally then cp'd -
SCENES="$SCRATCH_DIR/atlas_data/scene_datasets/habitat-test-scenes"
if [ ! -f "$SCENES/skokloster-castle.glb" ]; then
    echo "== Downloading Habitat test scenes"
    git lfs install --skip-repo
    python -m habitat_sim.utils.datasets_download --uids habitat_test_scenes --data-path "$LOCAL_STAGE/data"
    # The downloader leaves a git checkout + symlinks into the staging dir; copy the real files only.
    src="$(ls -d "$LOCAL_STAGE"/data/versioned_data/habitat_test_scenes* | head -1)"
    mkdir -p "$SCENES"
    (cd "$src" && tar --exclude=.git -cf - .) | (cd "$SCENES" && tar -xf -)
    rm -rf "$LOCAL_STAGE"
fi
ls "$SCENES" | head

echo
echo "== Done. Next: build the CUDA rasterizers with   sbatch hpc/build_ext.sbatch"
