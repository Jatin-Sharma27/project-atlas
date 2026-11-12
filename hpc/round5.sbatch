#!/bin/bash
# Round 5 batch: labelled benchmark + full comparison + ablations + MP3D + sim-to-real noise. <=3.5 h, 24 GB slice.
#SBATCH --job-name=atlas-r5
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
set +e    # one failing experiment must not cancel the others
PY=("${RUN[@]}" python)
echo "== [1/4] segmentation benchmark (MP3D, labelled)"
[ -f outputs/round5/segmentation/segmentation.json ] || "${PY[@]}" scripts/eval_segmentation.py --views 80
echo "== [2/4] apartment_1: paper / ours / ablations"
"${PY[@]}" scripts/run_eval.py --scene apartment_1 --targets tv sofa plant "dining table" --seeds 0 1 2 \
    --rules paper ours ours-nocontrast ours-nocrop --steps 400 --videos 1 --out outputs/round5/apartment
echo "== [3/4] MP3D 17DRP5sb8fy (dataset labels): paper vs ours"
"${PY[@]}" scripts/run_eval.py --scene 17DRP5sb8fy --targets tv sofa bed toilet sink chair --seeds 0 1 2 \
    --rules paper ours --steps 400 --videos 1 --out outputs/round5/mp3d
echo "== [4/4] sim-to-real noise (ours)"
"${PY[@]}" scripts/run_eval.py --scene apartment_1 --targets tv sofa plant "dining table" --seeds 0 1 2 \
    --rules ours --steps 400 --depth-noise 0.01 --pose-drift 0.005 --out outputs/round5/noise_medium
"${PY[@]}" scripts/run_eval.py --scene apartment_1 --targets tv sofa plant "dining table" --seeds 0 1 2 \
    --rules ours --steps 400 --depth-noise 0.03 --pose-drift 0.02 --out outputs/round5/noise_high
echo "== round 5 done"
