#!/bin/bash
# A95 Table 6 test + A96 HOV-SG-protocol 3D segmentation rescore (scripts/reproduce_atlas.py). Smoke tests first.
#  A95: HOV-SG's recorded 00824 poses, submaps never offloaded (radius 1e9), densified against the current submap only
#       (2 m and 5 m submaps): does "no submaps" then reach the paper's 16.32 GB / ~2.6 M Gaussians?
#  A96: coverage-walk map (as outputs/repro), seg3d scored with 68 HM3D classes AND HOV-SG's ScanNet-20 protocol.
#SBATCH --job-name=atlas-a95a96
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
export SLURM_SUBMIT_DIR="$HOME/project-atlas"
cd "$SLURM_SUBMIT_DIR"
source hpc/common.sh
"${RUN[@]}" python scripts/reproduce_atlas.py --parts seg3d --max-frames 80 --waypoints 3 --out outputs/repro_smoke_a96 || { echo "== a96 smoke FAILED"; exit 1; }
"${RUN[@]}" python scripts/reproduce_atlas.py --parts table6 --trajectory hovsg --max-frames 60 \
    --table6-runs none_remap:2:1e9:submap --out outputs/repro_smoke_a95 || { echo "== a95 smoke FAILED"; exit 1; }
echo "== smoke ok"
"${RUN[@]}" python scripts/reproduce_atlas.py --parts seg3d --out outputs/repro_seg20
echo "== a96 done"
"${RUN[@]}" python scripts/reproduce_atlas.py --parts table6 --trajectory hovsg --max-frames 3000 \
    --table6-runs none_remap:2:1e9:submap none_remap5:5:1e9:submap --out outputs/repro_hovsg_remap
echo "== a95 done"
