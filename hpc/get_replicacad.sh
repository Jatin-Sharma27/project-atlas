#!/bin/bash
# Round 7: a second labelled house. ReplicaCAD (CC BY 4.0, Meta) is an artist-made copy of a real apartment whose
# furniture are separate objects with names (frl_apartment_sofa, ..._tv_screen, ...) and exact poses, so ground
# truth comes from the scene file itself, not from noisy scan labels (A50, A54). Run on the login node (compute
# nodes have no internet, A11). Staged on local disk, then copied to scratch (Lustre 'Bad address' bug, A19).
set -eo pipefail
source hpc/lustre_safe.sh
DST="$ATLAS_DATA/replica_cad"
git lfs install --skip-repo
# plain git (habitat_sim's downloader needs libOpenGL, which the login node lacks)
mkdir -p "$LOCAL_STAGE"
git clone -q --depth 1 --branch v1.6 https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset "$LOCAL_STAGE/rc"
src="$LOCAL_STAGE/rc"
rm -rf "$DST"; mkdir -p "$DST"
(cd "$src" && tar --exclude=.git -cf - .) | (cd "$DST" && tar -xf -)
rm -rf "$LOCAL_STAGE"
du -sh "$DST"; ls "$DST" "$DST/configs/scenes" | head -20; ls "$DST/navmeshes" | head
