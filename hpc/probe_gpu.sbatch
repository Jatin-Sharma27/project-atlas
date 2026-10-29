#!/bin/bash
# GPU probe: what card/driver/arch we get, and whether EGL (needed by Habitat) is visible.
# Cost: <=10 min on a 24 GB slice (~0.08 credits). Needs no conda env.
#SBATCH --job-name=atlas-probe
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

echo "== host: $(hostname)  date: $(date)"
echo "== nvidia-smi"
nvidia-smi
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
nvidia-smi -L

echo "== MIG mode"
nvidia-smi --query-gpu=mig.mode.current --format=csv 2>/dev/null

echo "== EGL vendor files (Habitat needs the NVIDIA one)"
ls -l /usr/share/glvnd/egl_vendor.d/ 2>/dev/null
ls /usr/lib64/libEGL_nvidia.so* /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so* 2>/dev/null

echo "== modules"
module avail 2>&1 | grep -iE "cuda|python|gcc|anaconda|conda|torch|apptainer|singularity" | head -40

echo "== container runtime (decides: Apptainer image vs conda env)"
which apptainer singularity 2>/dev/null || echo "no apptainer/singularity on PATH"

echo "== compilers"
gcc --version | head -1
which nvcc && nvcc --version | tail -2

echo "== internet from compute node"
timeout 5 curl -sI https://github.com | head -1 || echo "no internet"

echo "== done"
