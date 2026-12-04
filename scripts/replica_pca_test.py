"""A100: does a better PCA recover ATLAS's Replica segmentation? (follows A99: the paper's released 24-d PCA collapses it)

Feature level, no mapping: every N-th frame of each scene, CLIP-DINOiser's 512-d features at a stride-8 pixel grid are
back-projected to world points (same points as eval_replica.py --diag-every) and scored with HOV-SG's Table I protocol
after compression with each basis:
  released-coco-24   ATLAS's ipca_coco_indoor_24.pt (what the paper ships; reproduces A99's 24-d row)
  habitat-24/48      our refit on Habitat test scenes (A26, job 6977), never saw Replica
  cross-24/48        fit on the OTHER Replica scene (room0 <- office0, office0 <- room0), never on the scene it scores
  full-512           no compression (upper bound for these features)
Fitting follows scripts/fit_pca.py (feature-resolution vectors, mean-centred, torch.pca_lowrank q=48, niter=4, seed 0).
Saves models/pca_replica_from_<scene>_<d>.pt for the map-level re-run (hpc/replica_pca.sbatch).

  python scripts/replica_pca_test.py --scenes room0 office0 --every 5 --out outputs/replica_pca
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import plyfile
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.stats import mode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402
from atlas_sim.semantics import set_vocabulary  # noqa: E402
from third_party.hovsg_eval import metric as M  # noqa: E402
from core.language_features import LanguageFeaturesManager  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scenes", nargs="+", default=["room0", "office0"])
p.add_argument("--data", default=os.path.join(os.environ.get("ATLAS_DATA", "data"), "replica"))
p.add_argument("--every", type=int, default=5)
p.add_argument("--max-frames", type=int, default=0)
p.add_argument("--models", default=os.path.join(atlas_sim.ROOT, "models"))
p.add_argument("--out", required=True)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

RELEASED = os.path.join(atlas_sim.ROOT, "third_party", "atlas", "models", "ipca_coco_indoor_24.pt")
W0, H0, FX0, FY0, CX0, CY0, DSCALE = 1200, 680, 600.0, 600.0, 599.5, 339.5, 6553.5     # as eval_replica.py
W, H = 320, 240
sx, sy = W / W0, H / H0
FX, FY, CX, CY = FX0 * sx, FY0 * sy, (CX0 + 0.5) * sx - 0.5, (CY0 + 0.5) * sy - 0.5

lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=RELEASED, region_rel_th=0.3)
cd = lfm.clipdino


def load_gt(scene):
    """As eval_replica.py (HOV-SG read_ply_and_assign_colors_replica + class handling)."""
    G = os.path.join(args.data, "gt", scene.replace("office", "office_").replace("room", "room_"), "habitat")
    info = json.load(open(os.path.join(G, "info_semantic.json")))
    ply = plyfile.PlyData.read(os.path.join(G, "mesh_semantic.ply"))
    V = np.vstack([ply["vertex"]["x"], ply["vertex"]["y"], ply["vertex"]["z"]]).T.astype(np.float64)
    faces = ply["face"]["vertex_indices"]
    lens = np.array([len(f) for f in faces])
    obj = np.repeat(np.asarray(ply["face"]["object_id"]), lens)
    o2c = {o["id"]: o["class_id"] for o in info["objects"]}
    cid = {0: "background", **{c["id"]: c["name"] for c in info["classes"] if c["id"] != 0}}
    ignore = [-1, 0] + [i for i, n in cid.items()
                        if any(w in n for w in ("wall", "floor", "ceiling", "door", "window", "background"))]
    return V[np.concatenate(faces)], np.array([o2c.get(int(o), 0) for o in obj]), cid, ignore


def frames(scene):
    S = os.path.join(args.data, "sequences", scene)
    rgbs = sorted(glob.glob(os.path.join(S, "results", "frame*.jpg")))
    deps = sorted(glob.glob(os.path.join(S, "results", "depth*.png")))
    poses = np.loadtxt(os.path.join(S, "traj.txt")).reshape(-1, 4, 4)
    idx = list(range(0, len(rgbs), args.every))[:args.max_frames or None]
    for i in idx:
        rgb = cv2.resize(cv2.cvtColor(cv2.imread(rgbs[i]), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
        d = cv2.resize(cv2.imread(deps[i], cv2.IMREAD_UNCHANGED).astype(np.float32) / DSCALE, (W, H),
                       interpolation=cv2.INTER_NEAREST)
        yield rgb, d, poses[i].astype(np.float64)


# --- 1. features: fitting vectors (feature resolution, as fit_pca.py) + scoring points (stride-8 grid, as A99) -----
DATA = {}
for scene in args.scenes:
    t0 = time.time()
    fit, P, F512 = [], [], []
    vv, uu = np.mgrid[4:H:8, 4:W:8]
    for rgb, d, c2w in frames(scene):
        color = torch.from_numpy(rgb).cuda().float().permute(2, 0, 1) / 255
        with torch.no_grad():
            raw = cd.get_clipdino_features(color[None]).float()[0]             # (512, h, w)
            _, full = lfm.get_features(color)                                  # (512, H, W), as the mapper sees it
        fit.append(raw.flatten(1).T.half().cpu())
        z = d[vv, uu]
        ok = (z > 0.1) & (z < 5.0)
        P.append((c2w @ np.stack([(uu[ok] - CX) / FX * z[ok], (vv[ok] - CY) / FY * z[ok], z[ok],
                                  np.ones(ok.sum())]))[:3].T)
        F512.append(full[:, torch.from_numpy(vv[ok]).cuda(), torch.from_numpy(uu[ok]).cuda()].T.half().cpu())
    DATA[scene] = {"fit": torch.cat(fit), "P": np.concatenate(P), "F": torch.cat(F512), "frames": len(fit)}
    print(f"{scene}: {len(fit)} frames, {len(DATA[scene]['P'])} points, {len(DATA[scene]['fit'])} fit vectors, "
          f"{time.time() - t0:.0f} s", flush=True)


# --- 2. bases ------------------------------------------------------------------------------------------------------
def basis(path):
    b = torch.load(path, map_location="cpu", weights_only=False)
    return torch.as_tensor(b["mean"]).cuda().float(), torch.as_tensor(b["V"]).cuda().float()


def fit_pca(x, dims=(24, 48)):
    x = x.cuda().float()
    mean = x.mean(0)
    torch.manual_seed(0)
    _, _, V = torch.pca_lowrank(x - mean, q=max(dims), center=False, niter=4)
    return {d: (mean, V[:, :d].T.contiguous()) for d in dims}


common = {"released-coco-24": basis(RELEASED),
          "habitat-24": basis(os.path.join(args.models, "pca_habitat_24.pt")),
          "habitat-48": basis(os.path.join(args.models, "pca_habitat_48.pt"))}
fitted = {}
for scene in args.scenes:
    fitted[scene] = fit_pca(DATA[scene]["fit"])
    for d, (m, Vb) in fitted[scene].items():
        torch.save({"mean": m.cpu().numpy(), "V": Vb.cpu().numpy(), "fit_on": f"replica {scene}",
                    "frames": DATA[scene]["frames"], "every": args.every},
                   os.path.join(args.models, f"pca_replica_from_{scene}_{d}.pt"))

# --- 3. score ------------------------------------------------------------------------------------------------------
REPORT = {"protocol": "HOV-SG evaluate_sem_seg.py replica branch on per-frame feature points (A100)",
          "every": args.every, "scenes": {}}
for scene in args.scenes:
    other = [s for s in args.scenes if s != scene]
    bases = dict(common)
    if other:
        bases["cross-24"], bases["cross-48"] = fitted[other[0]][24], fitted[other[0]][48]
    bases["full-512"] = None
    gt_pts, gt_lab, cid, ignore = load_gt(scene)
    labels_id, names = list(cid.keys()), list(cid.values())
    set_vocabulary(lfm, names[1], names[2:])
    E = F.normalize(cd.model.clip_backbone.decode_head.class_embeddings.float(), dim=1)
    assert E.shape[0] == len(names)
    Pts, F512 = DATA[scene]["P"], DATA[scene]["F"]
    _, nn = cKDTree(Pts).query(gt_pts, k=5, workers=-1)               # same points for every basis
    R = {"points": int(len(Pts)), "frames": DATA[scene]["frames"],
         "cross_fit_on": other[0] if other else None, "bases": {}}
    for name, b in bases.items():
        t0 = time.time()
        labs, cos = [], []
        for j in range(0, len(F512), 100000):
            x = F512[j:j + 100000].cuda().float()
            if b is not None:
                m, Vb = b
                r = ((x - m) @ Vb.T) @ Vb + m
                cos.append(F.cosine_similarity(r, x, dim=1).cpu())
                x = r
            labs.append((F.normalize(x, dim=1) @ E.T).argmax(1).cpu())
        lab = np.array(labels_id)[torch.cat(labs).numpy()]
        it = mode(lab[nn], axis=1, keepdims=False).mode
        a, g = it.reshape(-1, 1), gt_lab.reshape(-1, 1)
        u, c = np.unique(it, return_counts=True)
        o = np.argsort(-c)[:4]
        R["bases"][name] = {"mIoU": round(float(M.mean_iou(a, g, ignore=ignore)), 4),
                            "F-mIoU": round(float(M.frequency_weighted_iou(a, g, ignore=ignore)), 4),
                            "mAcc": round(float(M.mean_accuracy(a, g, ignore=ignore)), 4),
                            "recon_cosine_median": round(float(torch.cat(cos).median()), 3) if cos else 1.0,
                            "top_predicted": {cid.get(int(u[k]), str(int(u[k]))): round(float(c[k] / c.sum()), 3)
                                              for k in o},
                            "s": round(time.time() - t0, 1)}
        print(f"{scene} {name:17s} {R['bases'][name]}", flush=True)
        REPORT["scenes"][scene] = R
        json.dump(REPORT, open(os.path.join(args.out, "pca_test.json"), "w"), indent=1)
print("== pca test done", flush=True)
