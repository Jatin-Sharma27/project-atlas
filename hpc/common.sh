#!/bin/bash
# Sourced at the top of every Project Atlas Slurm job. Keeps jobs self-contained and polite on a shared cluster:
#   - everything lives in this user's own folders (no system changes, no sudo)
#   - CPU threads are capped to what the job booked; GPU selection is left entirely to Slurm
#   - per-job temp files go to scratch and are deleted when the job ends
#   - runs inside the Apptainer image if one was built, otherwise in the user-space conda env
set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SCRATCH_DIR="/scratch/$USER"
# Second account (Prasham's, Nov 2026): set ATLAS_SHARED_USER=jatin.sharma.ug23 to use that user's conda env, data and
# model cache read-only (shared with setfacl); temp files and outputs stay in this user's own folders.
SHARED_USER="${ATLAS_SHARED_USER:-$USER}"
SHARED_SCRATCH="/scratch/$SHARED_USER"
SHARED_HOME="$(eval echo "~$SHARED_USER")"
SIF="$SHARED_SCRATCH/containers/atlas.sif"

# Model weights were cached once by setup_env.sh (in /home: few large files). Jobs never download.
export HF_HOME="$SHARED_HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export ATLAS_DATA="$SHARED_SCRATCH/atlas_data"
# Flush prints immediately: a native crash (e.g. Habitat's EGL abort) otherwise swallows buffered output.
export PYTHONUNBUFFERED=1

# Use only the CPU threads Slurm gave us (numpy/torch otherwise grab every core on the node).
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
# CUDA_VISIBLE_DEVICES is set by Slurm to our slice; never override it (HPC guide rule).

# Private temp dir per job, removed on exit even if the job fails or is cancelled.
export TMPDIR="$SCRATCH_DIR/tmp/${SLURM_JOB_ID:-manual}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

# Habitat rendering on MIG slices (docs/engineering_log.md, A23): the RTX PRO 6000 MIG profiles are
# compute-only, so NVIDIA EGL exposes no device. We render with Mesa's CPU rasterizer (llvmpipe) instead.
# Habitat always picks EGL device 0, which is Mesa's driverless view of the NVIDIA card, so we hide
# /dev/dri in a private user+mount namespace (no root needed); CUDA uses /dev/nvidia* and is unaffected.
# Python code must create the simulator with gpu_device_id=-1.
export LP_NUM_THREADS="$OMP_NUM_THREADS"
HIDE_DRI=(unshare --user --map-root-user --mount sh -c 'mount -t tmpfs none /dev/dri && exec "$0" "$@"')

if [ -f "$SIF" ]; then
    # --nv exposes only the GPU slice Slurm allocated; binds give access to our own folders only.
    RUN=(apptainer exec --nv --bind "$PROJECT_DIR,$SCRATCH_DIR,$SHARED_SCRATCH" "$SIF")
    echo "== runtime: container $SIF"
else
    source "$SHARED_SCRATCH/miniforge3/etc/profile.d/conda.sh"
    set +u   # conda/cuda-nvcc activation hooks read unset variables (NVCC_PREPEND_FLAGS)
    conda activate atlas
    set -u
    export CUDA_HOME="$CONDA_PREFIX"
    RUN=("${HIDE_DRI[@]}")
    echo "== runtime: conda env 'atlas' (rendering: Mesa llvmpipe, /dev/dri hidden)"
fi

echo "== job ${SLURM_JOB_ID:-manual} on $(hostname)  gpus=${CUDA_VISIBLE_DEVICES:-none}  cpus=$OMP_NUM_THREADS  $(date)"
cd "$PROJECT_DIR"
