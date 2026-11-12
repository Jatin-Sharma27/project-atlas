"""Paper-style labelled benchmark (Round 5): open-vocabulary semantic segmentation on Matterport3D frames.

The paper scores its language map on ScanNet labels (mIoU, mAcc, F-mIoU; its Table 4). ScanNet/HM3D need an access
request, so we use Habitat's labelled MP3D example house (17DRP5sb8fy), never used to fit our PCA. For random views,
every pixel is assigned the best-matching category of the house's vocabulary from CLIP-DINOiser features, and scored
against the semantic camera's ground truth. Feature variants:
  full-512 (upper bound) | PCA released (COCO, paper) | PCA refit-24 (ours) | PCA refit-48 (ours)
Note: 2D per-frame segmentation (the paper's ScanNet number is 3D, on the map); same metrics, simpler protocol.

Usage: python scripts/eval_segmentation.py --views 60
"""
import argparse
import json
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402
from atlas_sim.semantics import set_vocabulary  # noqa: E402
from core.language_features import LanguageFeaturesManager  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--views", type=int, default=60)
p.add_argument("--out", default="outputs/round5/segmentation")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

SD = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "mp3d_example")
env = HabitatEnv(os.path.join(SD, "17DRP5sb8fy", "17DRP5sb8fy.glb"), seed=7,
                 dataset_config=os.path.join(SD, "mp3d.scene_dataset_config.json"), semantic=True)
scene = env.sim.semantic_scene
SKIP = {"", "void", "misc", "objects"}                      # MP3D "unlabelled / catch-all" classes
NICE = {"tv_monitor": "tv", "chest_of_drawers": "chest of drawers"}
cats = sorted({o.category.name() for o in scene.objects if o is not None and o.category} - SKIP)
words = [NICE.get(c, c.replace("_", " ")) for c in cats]
id2cls = np.full(len(scene.objects) + 1, -1)
for o in scene.objects:
    if o is not None and o.category and o.category.name() in cats:
        id2cls[int(o.id.split("_")[-1])] = cats.index(o.category.name())
print(f"vocabulary ({len(words)}): {words}", flush=True)

frames = []
while len(frames) < args.views:
    rgb, depth, _ = env.reset_good(tries=5)
    sem = id2cls[np.clip(env.semantic_frame(), 0, len(id2cls) - 1)]
    if (sem >= 0).mean() > 0.4:                              # skip views that are mostly unlabelled
        frames.append((rgb, sem))
env.close()

variants = {"full-512": None,
            "PCA released (COCO, paper)": os.path.join(atlas_sim.ROOT, "third_party", "atlas", "models",
                                                       "ipca_coco_indoor_24.pt"),
            "PCA refit-24 (ours)": "models/pca_habitat_24.pt",
            "PCA refit-48 (ours)": "models/pca_habitat_48.pt"}
lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=variants["PCA refit-24 (ours)"])
set_vocabulary(lfm, words[0], words[1:])                    # text classifier over the whole vocabulary
cd = lfm.clipdino
emb = cd.model.clip_backbone.decode_head.class_embeddings[1:].float()   # drop "background"; rows follow `words`

feats = []
for rgb, _ in frames:
    x = torch.from_numpy(rgb).cuda().float().permute(2, 0, 1)[None] / 255
    with torch.no_grad():
        f = cd.get_clipdino_features(x).float()[0]           # (512, h, w)
    feats.append(F.interpolate(f[None], size=rgb.shape[:2], mode="bilinear", align_corners=False)[0])


def load_pca(path):
    if path is None:
        return None, None
    pca = torch.load(path, map_location="cpu", weights_only=False)
    return torch.tensor(pca["mean"]).cuda().float(), torch.tensor(pca["V"]).cuda().float()


def predict(f, mean, V):
    x = f.flatten(1).T                                       # (HW, 512)
    if V is not None:
        x = ((x - mean) @ V.T) @ V + mean
    return x, (F.normalize(x, dim=1) @ emb.T).argmax(1)


results = {}
K = len(words)
for name, path in variants.items():
    mean, V = load_pca(path)
    inter, union, gt_count = np.zeros(K), np.zeros(K), np.zeros(K)
    cos = []
    for f, (_, gt) in zip(feats, frames):
        x, pred = predict(f, mean, V)
        if V is not None:
            cos.append(F.cosine_similarity(x, f.flatten(1).T, dim=1).mean().item())
        pred = pred.view(gt.shape).cpu().numpy()
        m = gt >= 0
        for k in range(K):
            g, pk = (gt == k) & m, (pred == k) & m
            inter[k] += (g & pk).sum()
            union[k] += (g | pk).sum()
            gt_count[k] += g.sum()
    present = gt_count > 0
    iou = inter[present] / np.maximum(union[present], 1)
    acc = inter[present] / gt_count[present]
    freq = gt_count[present] / gt_count[present].sum()
    results[name] = {"mIoU": round(float(iou.mean()), 3), "mAcc": round(float(acc.mean()), 3),
                     "F-mIoU": round(float((freq * iou).sum()), 3),
                     "pixel_acc": round(float(inter.sum() / gt_count.sum()), 3),
                     "reconstruction_cosine": round(float(np.mean(cos)), 3) if cos else 1.0,
                     "per_class_IoU": {words[k]: round(float(i), 3) for k, i in zip(np.nonzero(present)[0], iou)}}
    print(name, {k: v for k, v in results[name].items() if k != "per_class_IoU"}, flush=True)

json.dump({"scene": "17DRP5sb8fy", "views": len(frames), "vocabulary": words, "results": results},
          open(os.path.join(args.out, "segmentation.json"), "w"), indent=1)

# examples: RGB | ground truth | full-512 | released PCA | refit-24   (grey = unlabelled)
pal = np.random.default_rng(1).integers(40, 255, (K + 1, 3)).astype(np.uint8)
pal[K] = 90
rows = []
for i in range(min(4, len(frames))):
    rgb, gt = frames[i]
    tiles = [rgb, pal[np.where(gt < 0, K, gt)]]
    for name in ["full-512", "PCA released (COCO, paper)", "PCA refit-24 (ours)"]:
        mean, V = load_pca(variants[name])
        tiles.append(pal[predict(feats[i], mean, V)[1].view(gt.shape).cpu().numpy()])
    rows.append(np.hstack(tiles))
imageio.imwrite(os.path.join(args.out, "examples.jpg"), np.vstack(rows))
