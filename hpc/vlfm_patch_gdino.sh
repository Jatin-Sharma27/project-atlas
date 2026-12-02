#!/bin/bash
# GroundingDINO's compiled CUDA op (groundingdino._C, multi-scale deformable attention) is not built in our
# PyTorch 2.7 / CUDA 12.8 venv, so the server crashed with "NameError: name '_C' is not defined" (job 18747, A91).
# GroundingDINO ships the same operator in pure PyTorch (multi_scale_deformable_attn_pytorch, grid_sample based)
# and uses it on CPU; this makes it use that version whenever _C failed to import. Same maths, slower, and not
# bit-identical to the CUDA kernel. Idempotent:   bash hpc/vlfm_patch_gdino.sh
set -eo pipefail
V="${VLFM_DIR:-/scratch/$USER/vlfm}"
f=$(ls "$V"/venv/lib/python3.*/site-packages/groundingdino/models/GroundingDINO/ms_deform_attn.py)
if grep -q '"_C" in globals()' "$f"; then
    echo "gdino already patched: $f"
else
    sed -i 's/if torch\.cuda\.is_available() and value\.is_cuda:/if torch.cuda.is_available() and value.is_cuda and "_C" in globals():/' "$f"
    grep -c '"_C" in globals()' "$f" | sed "s|^|gdino fallback patched ($f): |"
fi
