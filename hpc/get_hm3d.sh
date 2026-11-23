#!/bin/bash
# Part 2, Step 0: download HM3D v0.2 (Habitat-Matterport 3D, academic non-commercial terms:
# https://matterport.com/matterport-end-user-license-agreement-academic-use-model-data). It is the dataset the ATLAS
# paper itself uses in simulation (scene 00824, its Table 6). Direct links from
# https://github.com/matterport/habitat-matterport-3dresearch (NOTE: they need a Matterport login, A60; this script only works where curl has that login. In practice: download in the browser and stream into /scratch with srun tar -x).
#
#   bash hpc/bg.sh start hm3d_minival bash hpc/get_hm3d.sh minival      (~630 MB, smoke test)
#   bash hpc/bg.sh start hm3d_val     bash hpc/get_hm3d.sh val          (~5.3 GB)
#
# Login node only (compute nodes have no internet, A11). One file at a time: download to node-local /tmp, check the
# size, untar onto scratch (tar writes like cp, which Lustre handles; A19), delete the tar. Never into the git repo.
set -eo pipefail
split="${1:?usage: get_hm3d.sh minival|val}"
source hpc/lustre_safe.sh
DST="/scratch/$USER/atlas_data/scene_datasets/hm3d/$split"
BASE="https://api.matterport.com/resources/habitat"
mkdir -p "$DST" "$LOCAL_STAGE"
trap 'rm -rf "$LOCAL_STAGE"' EXIT
echo "free on /tmp: $(df -h /tmp | tail -1)"
for kind in habitat semantic-annots semantic-configs; do
    f="hm3d-$split-$kind-v0.2.tar"
    if [ -f "$DST/.done_$kind" ]; then echo "== $f already unpacked, skipped"; continue; fi
    echo "== $f"
    curl -fL --retry 5 --retry-delay 10 -C - -o "$LOCAL_STAGE/$f" "$BASE/$f"
    head -c 512 "$LOCAL_STAGE/$f" | grep -qi "<html" && { echo "got an HTML page, not a tar: access refused?"; exit 1; }
    echo "   size $(du -h "$LOCAL_STAGE/$f" | cut -f1)"
    tar -xf "$LOCAL_STAGE/$f" -C "$DST"
    rm -f "$LOCAL_STAGE/$f"
    touch "$DST/.done_$kind"
done
echo "== unpacked into $DST"; du -sh "$DST"
find "$DST" -maxdepth 2 -name "*.json" | head
echo "scenes with semantics: $(find "$DST" -name '*.semantic.txt' | wc -l); habitat meshes: $(find "$DST" -name '*.basis.glb' | wc -l)"
find "$DST" -maxdepth 2 -type d -name "00824*"
