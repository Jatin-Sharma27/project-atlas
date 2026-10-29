#!/bin/bash
# Compile the two Gaussian-splatting rasterizers (CUDA extensions) into the conda env.
# Runs on an rtx node WITHOUT a GPU (the cluster has no cpu partition); compiling needs only nvcc.
# Submit from the project dir after hpc/setup_env.sh:   sbatch hpc/build_ext.sbatch
#SBATCH --job-name=atlas-build
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
if [ ${#RUN[@]} -gt 0 ]; then echo "Container in use: rasterizers are already built into it. Nothing to do."; exit 0; fi
# No GPU on this node, so name the target archs explicitly:
# 8.9 = Ada (RTX 6000 Ada), 9.0 = Hopper (H200), 12.0 = Blackwell (RTX PRO 6000).
export TORCH_CUDA_ARCH_LIST="8.9;9.0;12.0"
export MAX_JOBS="$OMP_NUM_THREADS"

nvcc --version | tail -2
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

source hpc/lustre_safe.sh   # build + install on local disk, then cp into the env (Errno 14 workaround)
pip_local --no-build-isolation --no-deps ./third_party/diff-gaussian-rasterization-w-depth
pip_local --no-build-isolation --no-deps ./third_party/diff-gaussian-rasterization-multi

python -c "import diff_gaussian_rasterization, diff_gaussian_rasterization_multi; print('rasterizers OK')"
