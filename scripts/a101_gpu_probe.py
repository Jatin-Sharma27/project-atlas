"""A101c: does rebuilding CLIP-DINOiser's vocabulary (set_vocabulary, run by every set_task) change the image features
ON THE GPU? The CPU probe (job 19897) found bit-identical features; mapping still changes after set_task (jobs 19886,
19911), so this checks the GPU path exactly as the mapper uses it (lfm.get_features, autocast) plus memory held.

  python scripts/a101_gpu_probe.py --scene room0
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402
from atlas_sim.semantics import set_vocabulary  # noqa: E402
from core.language_features import LanguageFeaturesManager  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scene", default="room0")
p.add_argument("--data", default=os.path.join(os.environ.get("ATLAS_DATA", "data"), "replica"))
p.add_argument("--pca", default=os.path.join(atlas_sim.ROOT, "third_party", "atlas", "models", "ipca_coco_indoor_24.pt"))
args = p.parse_args()

rgbs = sorted(glob.glob(os.path.join(args.data, "sequences", args.scene, "results", "frame*.jpg")))
frames = []
for i in (0, 150, 299):
    rgb = cv2.resize(cv2.cvtColor(cv2.imread(rgbs[i]), cv2.COLOR_BGR2RGB), (320, 240), interpolation=cv2.INTER_AREA)
    frames.append(torch.from_numpy(rgb).cuda().float().permute(2, 0, 1) / 255)

lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=args.pca, region_rel_th=0.3)
GB = 2 ** 30


def snap(tag):
    torch.cuda.synchronize()
    with torch.no_grad():
        out = [lfm.get_features(c) for c in frames]
    mdl = lfm.clipdino.model
    dt = sorted({str(q.dtype) for q in mdl.parameters()})
    print(f"{tag:28s} alloc {torch.cuda.memory_allocated() / GB:.2f} GB  model params {sum(q.numel() for q in mdl.parameters()) / 1e6:.1f} M "
          f"{dt}  training={mdl.training}  apply_found={getattr(mdl, 'apply_found', None)}", flush=True)
    return out


def compare(a, b, tag):
    for j, ((a24, a512), (b24, b512)) in enumerate(zip(a, b)):
        print(f"   {tag} frame {j}: 24-d max|diff| {float((a24 - b24).abs().max()):.3e}  "
              f"512-d max|diff| {float((a512 - b512).abs().max()):.3e}  "
              f"512-d cosine min {float(F.cosine_similarity(a512, b512, dim=0).min()):.6f}", flush=True)


base = snap("initial model ('door')")
again = snap("same model, second pass")
compare(base, again, "repeat")
set_vocabulary(lfm, "sofa", ["table", "chair", "lamp"])
one = snap("after 1st set_vocabulary")
compare(base, one, "rebuild 1")
set_vocabulary(lfm, "table", ["sofa", "cushion"])
two = snap("after 2nd set_vocabulary")
compare(base, two, "rebuild 2")
import gc  # noqa: E402
gc.collect()
torch.cuda.empty_cache()
print(f"after gc: alloc {torch.cuda.memory_allocated() / GB:.2f} GB, peak {torch.cuda.max_memory_allocated() / GB:.2f} GB")
print("== a101 gpu probe done")
