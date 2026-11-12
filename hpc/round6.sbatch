#!/bin/bash
# Round 6 (one 24 GB slice, <=4 h):
#   1. finish the Round 5 apartment comparison (crashed at episode 11, A49; resumes past finished episodes)
#   1b. re-run MP3D paper vs ours with corrected ground truth (Round 5 MP3D labels were wrong, A50)
#   2. replay every logged LLaVA question through LLaVA-OneVision 0.5B (the agent's own model: sanity check)
#   3. ... and through LLaVA-OneVision 7B (does a 14x bigger checker answer better on identical inputs?)
#   4. live test: our agent in the unseen MP3D house with 7B as the checker (does it change the outcome?)
#SBATCH --job-name=atlas-r6
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

source "$SLURM_SUBMIT_DIR/hpc/common.sh"
set +e    # one failing experiment must not cancel the others
PY=("${RUN[@]}" python)

echo "== [1/4] apartment_1: finish paper / ours / ablations (resume)"
"${PY[@]}" scripts/run_eval.py --scene apartment_1 --targets tv sofa plant "dining table" --seeds 0 1 2 \
    --rules paper ours ours-nocontrast ours-nocrop --steps 400 --videos 1 --out outputs/round5/apartment

echo "== [1b] MP3D 17DRP5sb8fy re-run with corrected labels: paper vs ours (3 distinct starts: seeds 10-12, A51)"
"${PY[@]}" scripts/run_eval.py --scene 17DRP5sb8fy --targets tv sofa bed toilet sink chair --seeds 0 1 2     --rules paper ours --steps 400 --videos 1 --start-offset 10 --out outputs/round6/mp3d

echo "== [2/4] VLM replay: LLaVA-OneVision 0.5B (the agent's own model)"
"${PY[@]}" scripts/replay_vlm.py --model llava-hf/llava-onevision-qwen2-0.5b-ov-hf --tag 0.5b --max-minutes 20 \
    --out outputs/round6/vlm_replay.csv

# 7B weights live on Lustre scratch; loading memory-maps them, which hits the Lustre 'Bad address' bug (A13), so
# copy them to the node's local disk first and delete them when the job ends.
LOCAL7B="/tmp/${USER}-${SLURM_JOB_ID}/llava-ov-7b"
trap 'rm -rf "$TMPDIR" "/tmp/${USER}-${SLURM_JOB_ID}"' EXIT
mkdir -p "$(dirname "$LOCAL7B")"
cp -r "/scratch/$USER/hf_models/llava-ov-7b" "$LOCAL7B" && echo "   copied 7B to $LOCAL7B ($(du -sh "$LOCAL7B" | cut -f1))"

echo "== [3/4] VLM replay: LLaVA-OneVision 7B"
"${PY[@]}" scripts/replay_vlm.py --model "$LOCAL7B" --tag 7b --max-minutes 40 --out outputs/round6/vlm_replay.csv

echo "== [4/4] live: ours with 7B checker, MP3D 17DRP5sb8fy (same starts as the re-run)"
"${PY[@]}" scripts/run_eval.py --scene 17DRP5sb8fy --targets tv sofa bed toilet sink chair --seeds 0 1 2 \
    --rules ours --steps 400 --videos 1 --start-offset 10 --vlm-model "$LOCAL7B" --out outputs/round6/mp3d_7b
echo "== round 6 done"
