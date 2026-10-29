"""Refit ATLAS's language-feature PCA on frames rendered in our Habitat scenes (docs/engineering_log.md, A26).

ATLAS stores CLIP-DINOiser features compressed to 24 dims with a PCA fit offline on COCO (paper Sec. III.A.1).
On Habitat renders the released basis reconstructs features poorly (cosine 0.80) and loses small objects.
This renders frames from the given scenes, fits PCA on their CLIP-DINOiser features, and compares bases:
reconstruction cosine on held-out frames + task relevancy on a reference frame for several prompts.

Usage: python scripts/fit_pca.py --scenes apartment_1 skokloster-castle van-gogh-room --out models
"""
import argparse
import os
import sys

import imageio
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402
from core.language_features import LanguageFeaturesManager  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scenes", nargs="+", default=["apartment_1", "skokloster-castle", "van-gogh-room"])
p.add_argument("--positions", type=int, default=60, help="random viewpoints per scene")
p.add_argument("--yaws", type=int, default=6, help="headings per viewpoint")
p.add_argument("--dims", type=int, nargs="+", default=[24, 48])
p.add_argument("--out", default="models")
p.add_argument("--reference-frame", default="outputs/check_env/check_env_frame.png")
args = p.parse_args()

data_dir = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "habitat-test-scenes")
released = os.path.join(atlas_sim.ROOT, "third_party", "atlas", "models", "ipca_coco_indoor_24.pt")
os.makedirs(args.out, exist_ok=True)
lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=released)
cd = lfm.clipdino


def clip_feats(rgb):
    x = torch.from_numpy(rgb).cuda().float().permute(2, 0, 1)[None] / 255
    with torch.no_grad():
        return cd.get_clipdino_features(x).float()[0]          # (512, h, w) at feature resolution


# --- 1. render frames, extract features ---------------------------------------------------
feats, sheets = [], {}
for scene in args.scenes:
    env = HabitatEnv(os.path.join(data_dir, f"{scene}.glb"), seed=1)
    frames = []
    for i in range(args.positions):
        env.reset(yaw_deg=0)
        for k in range(args.yaws):
            rgb, _, _ = env.reset(start=env.position, yaw_deg=360 * k / args.yaws)
            feats.append(clip_feats(rgb).flatten(1).T.cpu())
            if i < 4:
                frames.append(rgb)
    env.close()
    sheets[scene] = frames
    rows = [np.hstack(frames[r * args.yaws:(r + 1) * args.yaws]) for r in range(4)]
    imageio.imwrite(os.path.join(args.out, f"contact_{scene}.jpg"), np.vstack(rows)[::2, ::2])
    print(f"{scene}: {args.positions * args.yaws} frames", flush=True)

n_frames = len(feats)
perm = np.random.default_rng(0).permutation(n_frames)
held = set(perm[: n_frames // 10].tolist())
train = torch.cat([f for i, f in enumerate(feats) if i not in held]).cuda()
test = torch.cat([f for i, f in enumerate(feats) if i in held]).cuda()
print(f"train vectors {tuple(train.shape)}, held-out {tuple(test.shape)}")

# --- 2. fit PCA (same procedure as clipdino_gpu.fit_pca, more components) -------------------
mean = train.mean(0)
torch.manual_seed(0)
_, _, V = torch.pca_lowrank(train - mean, q=max(args.dims), center=False, niter=4)
bases = {"released-coco-24": (cd.mean.float(), cd.V.float())}
for d in args.dims:
    Vd = V[:, :d].T.contiguous()
    bases[f"habitat-{d}"] = (mean, Vd)
    torch.save({"mean": mean.cpu().numpy(), "V": Vd.cpu().numpy()}, os.path.join(args.out, f"pca_habitat_{d}.pt"))

# --- 3. compare ------------------------------------------------------------------------------
print("\n== held-out reconstruction (cosine, mean over feature vectors)")
for name, (m, Vb) in bases.items():
    rec = ((test - m) @ Vb.T) @ Vb + m
    print(f"   {name:18s} {F.cosine_similarity(rec, test, dim=1).mean():.3f}")

prompts = ["painting", "chandelier", "window", "chair", "table", "sofa", "bed", "floor"]
ref = imageio.imread(args.reference_frame)[..., :3]
f = clip_feats(ref)                                            # (512, h, w)
print(f"\n== max relevancy on {args.reference_frame}")
print("   " + "prompt".ljust(11) + "full-512".rjust(10) + "".join(n.rjust(20) for n in bases))
for prompt in prompts:
    lfm.set_prompt(f"{prompt},background")
    with torch.no_grad():
        row = [cd.get_relevancy(f[None])[0, 1].max().item()]
        for m, Vb in bases.values():
            rec = (((f.flatten(1).T - m) @ Vb.T) @ Vb + m).T.reshape(f.shape)
            row.append(cd.get_relevancy(rec[None])[0, 1].max().item())
    print("   " + prompt.ljust(11) + "".join(f"{v:10.2f}" if i == 0 else f"{v:20.2f}" for i, v in enumerate(row)))
print(f"\nsaved: {', '.join(f'pca_habitat_{d}.pt' for d in args.dims)} and contact sheets in {args.out}/")
