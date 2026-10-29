#!/bin/bash
# Small compatibility patches to the cloned third-party sources. Idempotent; called by setup_env.sh,
# can also be run on its own (login node, instant):   bash hpc/patch_third_party.sh
set -eo pipefail
TP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/third_party"

# torch>=2.6 defaults torch.load(weights_only=True), which rejects CLIP-DINOiser's PCA file / checkpoint
# (they contain numpy arrays). Both are the authors' published files, so load them as before.
f="$TP/atlas/clip_dinoiser/clipdino_gpu.py"
sed -i -e 's/torch\.load(data_path)/torch.load(data_path, weights_only=False)/' \
       -e "s/torch\.load(self\.checkpoint_path, map_location='cpu')/torch.load(self.checkpoint_path, map_location='cpu', weights_only=False)/" "$f"
grep -c "weights_only=False" "$f" | sed 's/^/clip_dinoiser torch.load calls patched: /'

# Newer GCC no longer pulls in <cstdint> transitively; the old rasterizer code needs it.
for d in "$TP/diff-gaussian-rasterization-w-depth" "$TP/diff-gaussian-rasterization-multi"; do
    h="$d/cuda_rasterizer/rasterizer_impl.h"
    if [ -f "$h" ] && ! grep -q "<cstdint>" "$h"; then
        sed -i '0,/#include/s//#include <cstdint>\n#include/' "$h"
    fi
done
echo "patches applied"
