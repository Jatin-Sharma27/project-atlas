#!/bin/bash
# Replica ground truth only (A98): official release streamed through tar, keeping <scene>/habitat/{mesh_semantic.ply,
# info_semantic.json} for the given Replica names (office_0, room_0, ...). Runs alongside get_replica.sh, which skips
# the ground-truth step when these files already exist. Login node only.
set -eo pipefail
DST="/scratch/$USER/atlas_data/replica/gt"
ST="/tmp/${USER}_replica_gt"
mkdir -p "$DST" "$ST"
want=(); for n in "$@"; do want+=("*$n/habitat/mesh_semantic.ply" "*$n/habitat/info_semantic.json"); done
echo "== streaming the official Replica release, keeping: ${want[*]}"
( for p in {a..q}; do
    echo "   part a$p" >&2
    curl -fsSL --retry 5 "https://github.com/facebookresearch/Replica-Dataset/releases/download/v1.0/replica_v1_0.tar.gz.parta$p"
  done ) | unpigz -p 8 | tar -x -C "$ST" --wildcards "${want[@]}"
find "$ST" -type d -name habitat | while read -r d; do sc=$(basename "$(dirname "$d")"); mkdir -p "$DST/$sc"; cp -a "$d" "$DST/$sc/"; done
rm -rf "$ST"
ls -la "$DST"/*/habitat/
echo "== replica gt OK"
