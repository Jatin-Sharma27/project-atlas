#!/bin/bash
# Why does diff_gaussian_rasterization_multi render 3 channels instead of NUM_CHANNELS=12? (login node, read-only)
cd "$(dirname "${BASH_SOURCE[0]}")/../third_party/diff-gaussian-rasterization-multi" || exit 1
echo "== setup.py"; cat setup.py
echo "== package dir"; ls diff_gaussian_rasterization* -d; ls diff_gaussian_rasterization*/
echo "== NUM_CHANNELS uses"; grep -rn "NUM_CHANNELS" --include=*.h --include=*.cu --include=*.cpp . | head -20
echo "== installed"
sp=/scratch/$USER/miniforge3/envs/atlas/lib/python3.9/site-packages
ls -d $sp/diff_gaussian* ; ls $sp/diff_gaussian_rasterization_multi/ $sp/diff_gaussian_rasterization/ 2>&1
grep -n "import\|_C" $sp/diff_gaussian_rasterization_multi/__init__.py | head -10
