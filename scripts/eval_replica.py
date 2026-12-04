"""ATLAS's map on Replica, scored exactly like HOV-SG's Table I (the protocol ATLAS's Table 4 follows) (A98).

Why Replica: ATLAS's Table 4 is on 5 ScanNet scenes, which need a signed licence. HOV-SG's released evaluation
(application/eval/evaluate_sem_seg.py) also covers Replica (office0-4, room0-2), and HOV-SG's Table I publishes
ConceptGraphs / ConceptFusion / HOV-SG numbers there, so our ATLAS port gets a row in a published comparison.
ATLAS itself reports no Replica number.

Data (hpc/get_replica.sh): NICE-SLAM's preprocessed RGB-D sequences (2,000 frames, 1200x680, depth png / 6553.5,
traj.txt = camera-to-world 4x4 per line, OpenCV axes) and the official Replica semantic mesh for ground truth.

Mapping: ATLAS as everywhere else in this repo (atlas_sim.AtlasMapper: CLIP-DINOiser + the paper's released 24-d
PCA, Gaussian splatting, 2 m submaps, every frame mapped, 10 mapping iterations), images resized to 320x240
(ATLAS Table 2) with the intrinsics scaled to match.

Scoring, as HOV-SG's evaluate_sem_seg.py (replica branch) + eval_utils.py:
  - classes: the scene's habitat/info_semantic.json 'classes', id 0 renamed 'background'; each map point gets the
    class whose text embedding is closest to its decoded feature (ATLAS's own CLIP-DINOiser text encoder, as ATLAS
    would query; HOV-SG uses its own CLIP ViT-H-14 with templates for its own features);
  - ground truth: every face vertex of habitat/mesh_semantic.ply (repeated per face, as read_ply_and_assign_colors_
    replica does), class = info_semantic 'objects' object_id -> class_id, unknown -> 0;
  - each GT point takes the most common label of its 5 nearest map points (knn_interpolation; ties -> smallest id,
    as np.bincount().argmax());
  - ignore ids -1, 0 and every class whose name contains wall / floor / ceiling / door / window / background;
  - metrics: third_party/hovsg_eval/metric.py, HOV-SG's own file, unchanged.

  python scripts/eval_replica.py --scene room0 [--max-frames 60] --out outputs/replica/room0
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402
from atlas_sim.mapper import AtlasMapper  # noqa: E402
from atlas_sim.semantics import set_vocabulary  # noqa: E402
from third_party.hovsg_eval import metric as M  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scene", required=True, help="NICE-SLAM name: office0..4, room0..2")
p.add_argument("--data", default=os.path.join(os.environ.get("ATLAS_DATA", "data"), "replica"))
p.add_argument("--max-frames", type=int, default=0)
p.add_argument("--every", type=int, default=1, help="map every N-th frame (upstream map_every = 1)")
p.add_argument("--pca", default=os.path.join(atlas_sim.ROOT, "third_party", "atlas", "models", "ipca_coco_indoor_24.pt"))
p.add_argument("--local-map-radius", type=float, default=10.0, help="paper Table 2: R_map = 10 m")
p.add_argument("--video-every", type=int, default=4, help="write every N-th mapped frame to video.mp4 (0 = no video)")
p.add_argument("--diag-every", type=int, default=0,
               help="A98 diagnostic: every N-th frame, keep CLIP-DINOiser's uncompressed 512-d and 24-d features at a "
                    "stride-8 pixel grid (back-projected to world points) and score them too (0 = off)")
p.add_argument("--task-switch", choices=["auto", "on", "off", "first", "late"], default="auto",
               help="switch the heatmap word (m.set_task) through the run; auto = only when recording video. Separated "
                    "from the video for the A101 test: job 19510's video run mapped differently. A101c: first = one "
                    "set_task at frame 0 only (as navigation does before its first map step); late = the usual "
                    "switches but skipping frame 0")
p.add_argument("--seed", type=int, default=None,
               help="A101: torch.manual_seed + np.random.seed before mapping (default: unseeded, as all earlier runs)")
p.add_argument("--protect-rng", action="store_true",
               help="A101: save/restore torch's CPU RNG state around set_task (its model rebuild consumes draws that "
                    "keyframe selection would otherwise get)")
p.add_argument("--out", required=True)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
RES = {"scene": args.scene, "protocol": "HOV-SG evaluate_sem_seg.py, replica branch (A98)"}


def save():
    json.dump(RES, open(os.path.join(args.out, "replica_eval.json"), "w"), indent=1)


# --- sequence ------------------------------------------------------------------------------------------------------
SEQ = os.path.join(args.data, "sequences", args.scene)
GT = os.path.join(args.data, "gt", args.scene.replace("office", "office_").replace("room", "room_"), "habitat")
rgbs = sorted(glob.glob(os.path.join(SEQ, "results", "frame*.jpg")))
deps = sorted(glob.glob(os.path.join(SEQ, "results", "depth*.png")))
poses = np.loadtxt(os.path.join(SEQ, "traj.txt")).reshape(-1, 4, 4)
assert len(rgbs) == len(deps) == len(poses) > 0, (len(rgbs), len(deps), len(poses))
idx = list(range(0, len(rgbs), args.every))
if args.max_frames:
    idx = idx[:args.max_frames]
W0, H0, FX0, FY0, CX0, CY0, DSCALE = 1200, 680, 600.0, 600.0, 599.5, 339.5, 6553.5     # NICE-SLAM configs/Replica
W, H = 320, 240
sx, sy = W / W0, H / H0
INTR = (FX0 * sx, FY0 * sy, (CX0 + 0.5) * sx - 0.5, (CY0 + 0.5) * sy - 0.5)


def load(i):
    rgb = cv2.cvtColor(cv2.imread(rgbs[i]), cv2.COLOR_BGR2RGB)
    d = cv2.imread(deps[i], cv2.IMREAD_UNCHANGED).astype(np.float32) / DSCALE
    assert rgb.shape[:2] == (H0, W0) and d.shape == (H0, W0), (rgb.shape, d.shape)
    return (cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA),
            cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST), poses[i].astype(np.float64))


# --- ground truth (read_ply_and_assign_colors_replica) ----------------------------------------------------------
import plyfile  # noqa: E402

t0 = time.time()
ply = plyfile.PlyData.read(os.path.join(GT, "mesh_semantic.ply"))
info = json.load(open(os.path.join(GT, "info_semantic.json")))
V = np.vstack([ply["vertex"]["x"], ply["vertex"]["y"], ply["vertex"]["z"]]).T.astype(np.float64)
faces = ply["face"]["vertex_indices"]
lens = np.array([len(f) for f in faces])
fidx = np.concatenate(faces)
obj = np.repeat(np.asarray(ply["face"]["object_id"]), lens)
gt_pts = V[fidx]
o2c = {o["id"]: o["class_id"] for o in info["objects"]}
gt_lab = np.array([o2c.get(int(o), 0) for o in obj])
# id 0 first: info_semantic.json starts at id 1 (no 0), so adding 0 afterwards put "background" last (job 19509, A98).
# Order only fixes which prompt is CLIP-DINOiser's background row; predictions map back through labels_id either way.
class_id_name = {0: "background", **{c["id"]: c["name"] for c in info["classes"] if c["id"] != 0}}
labels_id = list(class_id_name.keys())
names = list(class_id_name.values())
ignore = [-1, 0] + [i for i, n in class_id_name.items()
                    if any(w in n for w in ("wall", "floor", "ceiling", "door", "window", "background"))]
RES["gt"] = {"points": int(len(gt_pts)), "classes_in_json": len(names), "classes_in_gt": int(len(np.unique(gt_lab))),
             "ignored_ids": len(ignore), "load_s": round(time.time() - t0, 1)}
print("gt:", RES["gt"], flush=True)

# --- check the (third-party mirror) sequence against the official mesh: back-project depth with the poses ------
from scipy.spatial import cKDTree  # noqa: E402

gtree = cKDTree(V)
chk = []
for i in idx[:: max(1, len(idx) // 20)]:
    _, d, c2w = load(i)
    v, u = np.mgrid[0:H:4, 0:W:4]
    z = d[::4, ::4]
    ok = (z > 0.1) & (z < 5)
    fx, fy, cx, cy = INTR
    xyz = (c2w @ np.stack([(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok], np.ones(ok.sum())]))[:3].T
    chk.append(gtree.query(xyz)[0])
chk = np.concatenate(chk)
RES["alignment"] = {"median_m": round(float(np.median(chk)), 4), "p90_m": round(float(np.percentile(chk, 90)), 4),
                    "points": int(len(chk))}
print("alignment (depth back-projected with traj.txt vs official mesh vertices):", RES["alignment"], flush=True)
save()
# Mesh vertices are a few cm apart, so a correct pose/depth gives a median of ~1-2 cm; a wrong axis convention or
# depth scale gives tens of cm. Stop rather than score a misaligned map.
assert RES["alignment"]["median_m"] < 0.05, "sequence does not line up with the official mesh: check poses / depth scale"

# --- video helpers (same style as the ObjectNav videos: 960 wide, dark header, labelled 320x240 panels) -------
import imageio  # noqa: E402
from atlas_sim.viz import ACCENT, DARK, _label, relevancy_overlay  # noqa: E402

# 'down' in the world = mean camera +y (OpenCV y points down in the image); snapped to the nearest axis
dn = poses[idx, :3, 1].mean(0)
UP_AX = int(np.argmax(np.abs(dn)))
UP_SIGN = -np.sign(dn[UP_AX])                                       # height = UP_SIGN * coordinate
PLANE = [a for a in range(3) if a != UP_AX]
hv = UP_SIGN * V[:, UP_AX]
FLOOR = float(np.percentile(hv, 2))
lo, hi = V[:, PLANE].min(0) - 0.2, V[:, PLANE].max(0) + 0.2
TD_H = 360
TD_SCALE = min(960 / (hi[0] - lo[0]), TD_H / (hi[1] - lo[1]))


def td_px(xyz):
    q = (xyz[:, PLANE] - lo) * TD_SCALE
    return q[:, 0].astype(int), q[:, 1].astype(int)


def topdown(xyz, col, trail=None, title=""):
    """Top-down raster of points below 1.8 m (ceiling cut), lower points drawn first so the top surface shows."""
    img = np.full((TD_H, 960, 3), DARK, np.uint8)
    h = UP_SIGN * xyz[:, UP_AX]
    keep = h < FLOOR + 1.8
    xyz, col, h = xyz[keep], col[keep], h[keep]
    o = np.argsort(h)
    u, v = td_px(xyz[o])
    ok = (u >= 0) & (u < 960) & (v >= 0) & (v < TD_H)
    img[v[ok], u[ok]] = col[o][ok]
    if trail is not None and len(trail) > 1:
        tu, tv = td_px(np.asarray(trail))
        import cv2 as _cv
        _cv.polylines(img, [np.stack([tu, tv], 1).astype(np.int32)], False, ACCENT, 2, _cv.LINE_AA)
        _cv.circle(img, (int(tu[-1]), int(tv[-1])), 6, ACCENT, -1, _cv.LINE_AA)
    _label(img, title, (8, 18), 0.5)
    return img


PREFER = ["sofa", "table", "chair", "lamp", "cushion", "bed", "tv-screen", "indoor-plant", "book", "cabinet",
          "plant", "pillow", "blinds", "rug", "bowl", "vase"]
QUERIES = [w for w in PREFER if w in set(names)][:5] or [n for n in names[1:] if n not in ("wall", "floor", "ceiling")][:5]
RES["video_queries"] = QUERIES
vid = None
if args.video_every:
    vid = imageio.get_writer(os.path.join(args.out, "video.mp4"), fps=12, codec="libx264", quality=8, macro_block_size=8)

# --- map -----------------------------------------------------------------------------------------------------------
from core.language_features import LanguageFeaturesManager  # noqa: E402

lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=args.pca, region_rel_th=0.3)
torch.cuda.reset_peak_memory_stats()
m = AtlasMapper(INTR, W, H, pca_path=args.pca, local_map_radius=args.local_map_radius, submap_distance=2.0,
                max_frames=len(idx) + 5, lfm=lfm)
times, trail = [], []
DIAG_P, DIAG_512, DIAG_24 = [], [], []
q_every = max(1, len(idx) // len(QUERIES))
SWITCH = (vid is not None) if args.task_switch == "auto" else args.task_switch in ("on", "first", "late")
if args.seed is not None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
RES["seed"], RES["protect_rng"] = args.seed, args.protect_rng
RES["task_switch"] = SWITCH
RES["task_switch_mode"] = args.task_switch
for k, i in enumerate(idx):
    rgb, d, c2w = load(i)
    if (SWITCH and k % q_every == 0 and k // q_every < len(QUERIES)
            and not (args.task_switch == "first" and k > 0) and not (args.task_switch == "late" and k == 0)):
        _rng = torch.get_rng_state() if args.protect_rng else None
        m.set_task(QUERIES[k // q_every])                           # heatmap word (changes torch's RNG stream: A101)
        if _rng is not None:
            torch.set_rng_state(_rng)
    torch.cuda.synchronize()
    t = time.time()
    m.step(rgb, d, c2w)
    torch.cuda.synchronize()
    times.append(time.time() - t)
    if args.diag_every and k % args.diag_every == 0:
        # same pixels, two feature versions: 512-d before PCA, and the 24-d code the map is trained on
        vv, uu = np.mgrid[4:H:8, 4:W:8]
        zz = np.asarray(d)[vv, uu]
        okd = (zz > 0.1) & (zz < 5.0)
        fx_, fy_, cx_, cy_ = INTR
        P = (c2w @ np.stack([(uu[okd] - cx_) / fx_ * zz[okd], (vv[okd] - cy_) / fy_ * zz[okd], zz[okd],
                             np.ones(okd.sum())]))[:3].T
        tv, tu = torch.from_numpy(vv[okd]).cuda(), torch.from_numpy(uu[okd]).cuda()
        DIAG_P.append(P.astype(np.float32))
        DIAG_512.append(m.last["feat_full"][:, tv, tu].T.half().cpu())
        DIAG_24.append(m.last["feat_img"][:, tv, tu].T.float().cpu())
    trail.append(c2w[:3, 3].copy())
    if vid is not None and k % args.video_every == 0:
        with torch.no_grad():
            ren, _ = m.render_view(c2w)
            rel = m.frame_relevancy()
            rel = rel.cpu().numpy() if torch.is_tensor(rel) else np.asarray(rel)
            pts = m.local_means_world()
            sel = torch.randperm(len(pts), device=pts.device)[:150000]
            col = (m.params["rgb_colors"].detach()[sel].clamp(0, 1) * 255).byte().cpu().numpy()
            pts = pts[sel].cpu().numpy()
        # contiguous copies: render_view returns a permuted (non-contiguous) array, which cv2.putText rejects (job 19506, A98)
        cam, rn, hm = (np.ascontiguousarray(x, dtype=np.uint8) for x in
                       (rgb, ren if ren is not None else np.zeros_like(rgb), relevancy_overlay(rgb, rel)))
        _label(cam, "Camera (recorded Replica sequence)", (8, 18))
        _label(rn, "ATLAS's map, rendered from this pose", (8, 18))
        _label(hm, f"CLIP heatmap: '{m.vocabulary[1] if hasattr(m, 'vocabulary') else QUERIES[0]}'", (8, 18))
        head = np.full((48, 960, 3), DARK, np.uint8)
        _label(head, f"ATLAS on Replica {args.scene}  |  frame {k + 1}/{len(idx)}  |  {m.params['means3D'].shape[0] / 1e6:.2f} M "
               f"Gaussians  |  {len(m.submap_manager.submaps)} submaps  |  {np.median(times[-50:]):.2f} s/frame", (12, 30), 0.6, ACCENT, 2)
        vid.append_data(np.vstack([head, np.hstack([cam, rn, hm]),
                                   topdown(pts, col, trail, "Map from above (colour = Gaussian colour, ceiling cut), line = camera path")]))
    if k % 200 == 0:
        print(f"   frame {k}/{len(idx)}  {np.median(times[-50:]):.2f} s/frame  gaussians {m.params['means3D'].shape[0]}  "
              f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB", flush=True)

means, feats = [m.local_means_world()], [m.params["features"].detach()]
local = set(int(i) for i in np.atleast_1d(m.submap_manager.local_submaps))
for i, s in enumerate(m.submap_manager.submaps):
    if i in local or s.params is None:
        continue
    mm = s.params["means3D"].detach().float().cuda()
    means.append((torch.from_numpy(s.anchor_h).float().cuda() @ torch.cat([mm, torch.ones_like(mm[:, :1])], 1).T).T[:, :3])
    feats.append(s.params["features"].detach().float().cuda())
means, feats = torch.cat(means), torch.cat(feats)
RES["map"] = {"frames": len(idx), "gaussians": int(len(means)), "submaps": len(m.submap_manager.submaps),
              "time_per_frame_s_median": round(float(np.median(times)), 3),
              "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
              "intrinsics_320x240": [round(x, 2) for x in INTR]}
print("map:", RES["map"], flush=True)
save()

# --- predicted label per map point: decoded 24-d feature vs the scene's class names --------------------------
assert names[0] == "background"
set_vocabulary(lfm, names[1], names[2:])                     # CLIP-DINOiser prompts ["background", *names[1:]]
E = F.normalize(lfm.clipdino.model.clip_backbone.decode_head.class_embeddings.float(), dim=1)  # rows: background, names[1:]
assert E.shape[0] == len(names), (E.shape, len(names))
PCA = torch.load(args.pca, map_location="cpu", weights_only=False)
Vp, MEAN = torch.as_tensor(PCA["V"]).cuda().float(), torch.as_tensor(PCA["mean"]).cuda().float()
with torch.no_grad():
    pi = torch.cat([(F.normalize(feats[j:j + 200000] @ Vp + MEAN, dim=1) @ E.T).argmax(1)
                    for j in range(0, len(feats), 200000)]).cpu().numpy()
pred_pts = means.cpu().numpy().astype(np.float64)
pred_lab = np.array(labels_id)[pi]

# --- knn_interpolation (k = 5, majority, ties -> smallest id) + HOV-SG's metrics ------------------------------
from scipy.stats import mode  # noqa: E402

t0 = time.time()
_, nn = cKDTree(pred_pts).query(gt_pts, k=5, workers=-1)
interp = mode(pred_lab[nn], axis=1, keepdims=False).mode
cover = cKDTree(pred_pts).query(gt_pts, k=1, workers=-1)[0]
lp, lg = interp.reshape(-1, 1), gt_lab.reshape(-1, 1)
per = M.per_class_iou(lp, lg, ignore=ignore)
RES["metrics"] = {"mIoU": round(float(M.mean_iou(lp, lg, ignore=ignore)), 4),
                  "F-mIoU": round(float(M.frequency_weighted_iou(lp, lg, ignore=ignore)), 4),
                  "mAcc": round(float(M.mean_accuracy(lp, lg, ignore=ignore)), 4),
                  "pAcc": round(float(M.pixel_accuracy(lp, lg, ignore=ignore)), 4),
                  "knn_s": round(time.time() - t0, 1)}
RES["gt_coverage"] = {"share_within_5cm": round(float((cover < 0.05).mean()), 3),
                      "share_within_20cm": round(float((cover < 0.2).mean()), 3)}
cl = np.unique(np.concatenate([lp[:, 0], lg[:, 0]]))
RES["per_class_iou"] = {class_id_name.get(int(c), str(int(c))): round(float(x), 3)
                        for c, x in zip(cl, np.atleast_1d(per)) if int(c) not in ignore and (lg[:, 0] == c).any()}
print("metrics:", RES["metrics"], "coverage:", RES["gt_coverage"], flush=True)
save()


def class_share(lab, top=6):
    u, c = np.unique(lab, return_counts=True)
    o = np.argsort(-c)[:top]
    return {class_id_name.get(int(u[j]), str(int(u[j]))): round(float(c[j] / c.sum()), 3) for j in o}


RES["predicted_class_share"] = {"map_points": class_share(pred_lab), "gt_points_after_knn": class_share(interp)}
print("predicted class share:", RES["predicted_class_share"], flush=True)
save()

if args.diag_every:
    # A98 diagnostic. Not HOV-SG's protocol where it changes the vocabulary (marked "oracle"): it splits the failure into
    # (a) compression: 512-d vs its own 24-d PCA code on identical points; (b) vocabulary: all 102 names vs only the names
    # present in this scene's GT; (c) background row: argmax with vs without CLIP-DINOiser's 'background' prompt;
    # (d) mapping: the Gaussian map's 24-d features vs the raw per-frame 24-d features.
    gt_present = np.isin(np.array(labels_id), np.unique(gt_lab))
    no_bg = np.array(labels_id) != 0

    def score(pts, logits_fn, n, cols):
        lab = np.array(labels_id)[cols.cpu().numpy()][torch.cat([logits_fn(j, min(j + 100000, n))[:, cols].argmax(1).cpu()
                                                   for j in range(0, n, 100000)]).numpy()]
        _, nn_ = cKDTree(pts).query(gt_pts, k=5, workers=-1)
        it = mode(lab[nn_], axis=1, keepdims=False).mode
        a, b = it.reshape(-1, 1), gt_lab.reshape(-1, 1)
        return {"mIoU": round(float(M.mean_iou(a, b, ignore=ignore)), 4),
                "F-mIoU": round(float(M.frequency_weighted_iou(a, b, ignore=ignore)), 4),
                "mAcc": round(float(M.mean_accuracy(a, b, ignore=ignore)), 4),
                "top_predicted": class_share(it, 4)}

    def by_cols(mask):
        return torch.from_numpy(np.where(mask)[0]).cuda()

    allc, oracle, nobg = by_cols(np.ones_like(no_bg)), by_cols(gt_present), by_cols(no_bg)
    Pf = np.concatenate(DIAG_P).astype(np.float64)
    F512 = torch.cat(DIAG_512)
    F24 = torch.cat(DIAG_24)
    l512 = lambda a, b: F.normalize(F512[a:b].cuda().float(), dim=1) @ E.T                          # noqa: E731
    l24f = lambda a, b: F.normalize(F24[a:b].cuda() @ Vp + MEAN, dim=1) @ E.T                        # noqa: E731
    l24g = lambda a, b: F.normalize(feats[a:b] @ Vp + MEAN, dim=1) @ E.T                             # noqa: E731
    # PCA reconstruction quality on these very pixels (cosine of 512-d vs decode(encode(512-d)))
    x = F.normalize(F512[:200000].cuda().float(), dim=1)
    xr = F.normalize(((F512[:200000].cuda().float() - MEAN) @ Vp.T) @ Vp + MEAN, dim=1)
    D = {"frame_points": int(len(Pf)), "frames_used": len(DIAG_P),
         "pca_reconstruction_cosine_median": round(float((x * xr).sum(1).median()), 3)}
    t0 = time.time()
    for name, pts, fn, cols in [
            ("frames_512d_all_classes", Pf, l512, allc),
            ("frames_24d_all_classes", Pf, l24f, allc),
            ("frames_512d_no_background", Pf, l512, nobg),
            ("frames_512d_oracle_gt_classes", Pf, l512, oracle),
            ("frames_24d_oracle_gt_classes", Pf, l24f, oracle),
            ("map_24d_no_background", pred_pts, l24g, nobg),
            ("map_24d_oracle_gt_classes", pred_pts, l24g, oracle)]:
        n = len(pts)
        D[name] = score(pts, fn, n, cols)
        print(f"diag {name}: {D[name]}", flush=True)
        RES["diagnostic"] = D
        save()
    D["seconds"] = round(time.time() - t0, 1)
    D["classes"] = {"all": int(len(labels_id)), "gt_present_oracle": int(gt_present.sum())}
    RES["diagnostic"] = D
    save()

if vid is not None:
    # end card: ground truth vs ATLAS's labels from above (same points, same colours), plus the scores
    rng = np.random.default_rng(0)
    pal = {c: rng.integers(40, 255, 3).astype(np.uint8) for c in np.unique(np.concatenate([gt_lab, interp]))}
    for c in ignore:
        pal[c] = np.array([70, 70, 78], np.uint8)                   # ignored classes (walls, floor, ...) grey in both
    sub = rng.choice(len(gt_pts), min(len(gt_pts), 400000), replace=False)
    half = lambda img: np.ascontiguousarray(img[:, ::2])            # noqa: E731  (strided views break cv2.putText)
    keys = np.array(sorted(pal))
    lut = np.stack([pal[c] for c in keys])
    paint = lambda lab: lut[np.searchsorted(keys, lab)]               # noqa: E731
    gt_img = half(topdown(gt_pts[sub], paint(gt_lab[sub]), None, ""))
    pr_img = half(topdown(gt_pts[sub], paint(interp[sub]), None, ""))
    _label(gt_img, "Ground truth labels (grey = ignored)", (8, 18), 0.5)
    _label(pr_img, "ATLAS's labels (same colours)", (8, 18), 0.5)
    head = np.full((48, 960, 3), DARK, np.uint8)
    _label(head, f"Replica {args.scene}: scored with HOV-SG's protocol", (12, 30), 0.65, ACCENT, 2)
    txt = np.full((240, 960, 3), DARK, np.uint8)
    mt = RES["metrics"]
    lines = [f"ATLAS (our port), this scene:  mIoU {mt['mIoU']:.3f}   F-mIoU {mt['F-mIoU']:.3f}   mAcc {mt['mAcc']:.3f}",
             "Published, Replica (8-scene average, HOV-SG Table I, ViT-H-14):",
             "   HOV-SG 0.231 / 0.386 / 0.304    ConceptGraphs 0.18 / 0.23 / 0.30    ConceptFusion 0.10 / 0.18 / 0.17",
             "Best classes here: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(RES["per_class_iou"].items(), key=lambda kv: -kv[1])[:5])]
    for j, ln in enumerate(lines):
        _label(txt, ln, (16, 40 + 46 * j), 0.6)
    card = np.vstack([head, txt, np.hstack([gt_img, pr_img])])
    for _ in range(12 * 6):
        vid.append_data(card)
    vid.close()
    imageio.imwrite(os.path.join(args.out, "labels_topdown.jpg"), card, quality=90)
print("== replica eval done", flush=True)
