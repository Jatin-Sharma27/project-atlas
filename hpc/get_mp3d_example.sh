#!/bin/bash
# Download Habitat's free Matterport3D example scene (17DRP5sb8fy) with semantic labels, INCLUDING the dataset config
# (it tells Habitat how the semantic mesh is oriented). Staged on local disk, then cp (hpc/lustre_safe.sh).
set -eo pipefail
source hpc/lustre_safe.sh
DST="$ATLAS_DATA/scene_datasets/mp3d_example"
git lfs install --skip-repo
python -m habitat_sim.utils.datasets_download --uids mp3d_example_scene --data-path "$LOCAL_STAGE/data" > /dev/null
src="$(ls -d "$LOCAL_STAGE"/data/versioned_data/mp3d_example_scene* | head -1)"
echo "== downloaded tree:"; (cd "$src" && find . -not -path "./.git*" | head -40)
rm -rf "$DST"; mkdir -p "$DST"
(cd "$src" && tar --exclude=.git -cf - .) | (cd "$DST" && tar -xf -)
rm -rf "$LOCAL_STAGE"
find "$DST" -name "*.json" | head; echo; find "$DST" -name "*.json" -exec cat {} \; | head -60
