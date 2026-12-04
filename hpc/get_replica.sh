#!/bin/bash
# Replica for the Table 4 benchmark without ScanNet (A98). Login node only (compute nodes have no internet, A11).
#   bash hpc/bg.sh start replica bash hpc/get_replica.sh room0 office0
# 1) RGB-D sequences + poses: NICE-SLAM's preprocessed Replica (what HOV-SG's evaluation uses). The official host
#    cvg-data.inf.ethz.ch timed out from the cluster and from our machine (2 Dec), so from the Hugging Face mirror
#    voviktyl/Replica-SLAM (same layout: results/frame*.jpg, depth*.png, traj.txt). Third-party copy: checked in
#    scripts/eval_replica.py by back-projecting depth with the poses onto the official semantic mesh.
# 2) Ground truth: the official Replica download (Replica Dataset Research Terms, non-commercial research), 17 x 2 GB
#    parts streamed through tar, keeping only <scene>/habitat/{mesh_semantic.ply,info_semantic.json}: nothing big stored.
# Staged on node-local disk, then cp onto scratch (Lustre 'Bad address' bug, A19).
set -eo pipefail
source hpc/lustre_safe.sh
DST="/scratch/$USER/atlas_data/replica"
source "/scratch/$USER/miniforge3/etc/profile.d/conda.sh"; set +u; conda activate atlas; set -u
unset HF_HUB_OFFLINE
mkdir -p "$DST/sequences" "$DST/gt" "$LOCAL_STAGE/gt"
trap 'rm -rf "$LOCAL_STAGE"' EXIT
scenes=("$@")
NICE=(office0 office1 office2 office3 office4 room0 room1 room2)
map_name() { case "$1" in office*) echo "office_${1#office}";; room*) echo "room_${1#room}";; esac; }

for s in "${scenes[@]}"; do
  if [ -f "$DST/sequences/$s/.done" ]; then echo "== $s sequence already there"; continue; fi
  echo "== $s: sequence from huggingface (voviktyl/Replica-SLAM)"
  # Anonymous Hugging Face requests from the shared cluster IP get rate-limited (HTTP 429 after ~800 files, A98):
  # 2 workers, a persistent stage dir (snapshot_download resumes), and a 5-minute wait after each 429.
  SEQ_STAGE="/tmp/${USER}_replica_seq"
  for attempt in $(seq 1 30); do
    python - "$s" "$SEQ_STAGE" <<'PY' && break
import sys
from huggingface_hub import snapshot_download
s, out = sys.argv[1], sys.argv[2]
snapshot_download("voviktyl/Replica-SLAM", repo_type="dataset", local_dir=out, allow_patterns=[f"{s}/*"], max_workers=2)
PY
    echo "   attempt $attempt failed ($(find "$SEQ_STAGE/$s" -type f 2>/dev/null | wc -l) files so far); waiting 300 s"; sleep 300
  done
  [ "$(find "$SEQ_STAGE/$s/results" -type f | wc -l)" -eq 4000 ] || { echo "== $s: incomplete download"; exit 1; }
  copy_tree_local "$SEQ_STAGE/$s" "$DST/sequences/$s"
  rm -rf "$SEQ_STAGE/$s"
  echo "   frames: $(ls "$DST/sequences/$s/results" | grep -c '^frame'), depth: $(ls "$DST/sequences/$s/results" | grep -c '^depth'), poses: $(wc -l < "$DST/sequences/$s/traj.txt")"
  touch "$DST/sequences/$s/.done"
done

want=()
for s in "${scenes[@]}"; do n=$(map_name "$s"); [ -f "$DST/gt/$n/habitat/mesh_semantic.ply" ] || want+=("$n/habitat/mesh_semantic.ply" "$n/habitat/info_semantic.json"); done
if [ ${#want[@]} -gt 0 ]; then
  echo "== ground truth from the official Replica release (streamed, ~34 GB read, only ${want[*]} kept)"
  ( for p in {a..q}; do
      curl -fsSL --retry 5 "https://github.com/facebookresearch/Replica-Dataset/releases/download/v1.0/replica_v1_0.tar.gz.parta$p"
    done ) | unpigz -p 8 | tar -x -C "$LOCAL_STAGE/gt" --wildcards "${want[@]/#/*}"
  # members may carry a leading './' or a top folder: move each <scene>/habitat/ found to $DST/gt/<scene>/habitat/
  find "$LOCAL_STAGE/gt" -type d -name habitat | while read -r d; do sc=$(basename "$(dirname "$d")"); mkdir -p "$DST/gt/$sc"; cp -a "$d" "$DST/gt/$sc/"; done
fi
for s in "${scenes[@]}"; do n=$(map_name "$s"); ls -la "$DST/gt/$n/habitat/"; done
du -sh "$DST"
echo "== replica OK"
