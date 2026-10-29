"""Why is 'painting' relevancy ~0.02 on a frame full of paintings?
Compares, per prompt: relevancy from full 512-d CLIP-DINOiser features vs. from the 24-d PCA features
(as ATLAS stores them), with raw [0,1] input (as ATLAS does) vs. ImageNet-normalized input.
Also reports how well PCA reconstructs the features (cosine similarity, cf. paper Fig. 4).
Usage: python scripts/diag_relevancy.py <frame.png> <out_dir>
"""
import os
import sys

import imageio
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "atlas"))
from core.language_features import LanguageFeaturesManager  # noqa: E402

frame_path, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
rgb = imageio.imread(frame_path)[..., :3]
img = torch.from_numpy(rgb).cuda().float().permute(2, 0, 1) / 255
mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
inputs = {"raw[0,1]": img, "imagenet-norm": (img - mean) / std}

lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24,
                              data_path=os.path.join(ROOT, "third_party", "atlas", "models", "ipca_coco_indoor_24.pt"))
cd = lfm.clipdino
prompts = ["painting", "chandelier", "window", "chair", "floor", "ceiling"]

heat = []
for in_name, x in inputs.items():
    with torch.no_grad():
        feat_pca, feat = cd.process_features(x)                       # (1,24,h,w), (1,512,h,w)
        rec = cd.pca_to_clip(feat_pca)
        cos = F.cosine_similarity(rec, feat, dim=1).mean().item()
    print(f"\n== input {in_name}: feature map {tuple(feat.shape[-2:])}, PCA reconstruction cosine {cos:.3f}")
    for p in prompts:
        lfm.set_prompt(f"{p},background")
        with torch.no_grad():
            r_full = cd.get_relevancy(feat)[0, 1]
            r_pca = cd.get_relevancy_from_pca(feat_pca)[0, 1]
        print(f"   {p:11s} full-512d max {r_full.max():.2f} mean {r_full.mean():.3f}   |   pca-24d max {r_pca.max():.2f} mean {r_pca.mean():.3f}")
        if in_name == "raw[0,1]":
            heat.append(torch.cat([r_full, r_pca], dim=1))

grid = torch.cat(heat, dim=0).cpu().numpy()            # rows: prompts; cols: full | pca
imageio.imwrite(os.path.join(out_dir, "relevancy_grid.png"), (np.clip(grid, 0, 1) * 255).astype(np.uint8))
print("\nsaved relevancy_grid.png (rows:", ", ".join(prompts), "| left: full 512-d, right: PCA 24-d)")
