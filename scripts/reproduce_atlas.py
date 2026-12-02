"""Reproduce every ATLAS result that can be reproduced in simulation (paper arXiv 2502.20386v2), on HM3D 00824.

What each part reproduces, and how faithfully:
  table6   Table 6: GPU memory of mapping 00824 with 2 m submaps / 5 m submaps / no submaps (paper: 9.68 / 12.51 /
           16.32 GB). Mapping only (CLIP-DINOiser + PCA-24 + Gaussian splatting + submaps), no LLaVA, the paper's own
           released PCA (third_party/atlas/models/ipca_coco_indoor_24.pt), upstream settings: map EVERY frame
           (active_gs_robot.py map_every=1), 10 mapping iterations, local map radius 5 m (SubmapManager default),
           320x240, depth <= 5 m. Trajectory: ours (deterministic coverage tour of the house: one 360 deg turn at each of
           N spread-out waypoints, shortest paths between them), because the paper's ("following [9]", HOV-SG) is not
           released. So the trend and order of magnitude are comparable, the exact GB are not.
  time     Table 4: time per frame (paper 0.21 s on ScanNet): median mapping time per frame in the same runs.
  render   Table 4 right / Table 5 metrics (PSNR, SSIM, depth RMSE) on the map's own renders vs the simulator's images.
           Two views per checked frame: "train" = the frame just mapped, "next" = the NEXT frame's pose rendered before it
           is mapped (a held-out view). Paper (outdoor robot data, different scene): PSNR 20.69, SSIM 0.80, RMSE 0.33 m.
  seg2d    Table 4 right, 2D mIoU of segmentation rendered from the map (paper: 0.30 on 5 outdoor classes with Grounded
           SAM 2 masks). Here: the map's rendered features vs HM3D's exact semantic camera, over this house's labelled
           categories (more classes, exact labels: harder, but the same measurement).
  seg3d    Table 4 left metrics (mIoU / mAcc / F-mIoU, paper on ScanNet: 0.15 / 0.27 / 0.16) computed the same way on
           the 3D map: every Gaussian gets the category of the nearest labelled ground-truth point (back-projected from
           the semantic camera) and the predicted category from its decoded 24-d feature. ScanNet itself needs a
           signed licence, so this is the same metric on HM3D, not the paper's dataset.
  fig15    Fig. 15: GPU time to collision-check a 5 m trajectory (140 points) against N Gaussians, N = 1e5 .. 1e7
           (paper: linear; > 1 s at 1e7 on an RTX 4000 Ada). The checker is not in the released code; written here
           from the paper's Eq. 2-4 (chance constraint, union bound, isotropic Gaussians).
  fig12    Fig. 12: a query selects the most relevant region node (ATLAS's own submap regions); the map is rendered
           from a standpoint facing it, next to the simulator's real image from the same pose (left map, right real).
  rstar    Eq. 4 / Fig. 7 / Table 2: the cut-off radius r* by bisection for the paper's values (r0 0.7 m, c 1.5,
           rho 1250 m^-3, delta 0.001) and Fig. 7's (c 1, delta 1e-4 and 0.838), with the paper's claim "~370k of
           ~2.5M Gaussians need checking" compared with the share inside r* in our map.

  python scripts/reproduce_atlas.py --parts all            -> outputs/repro/{repro.json, report.md, *.png}
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402
from atlas_sim.frames import habitat_to_atlas  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scene", default="00824-Dd4bFSTQ8gi")
p.add_argument("--parts", nargs="+", default=["all"])
p.add_argument("--waypoints", type=int, default=14)
p.add_argument("--max-frames", type=int, default=1400)
p.add_argument("--trajectory", choices=["ours", "hovsg"], default="ours", help="camera path: our coverage walk, or HOV-SG's recorded poses (the paper's Table 6 source)")
p.add_argument("--hovsg-poses", default="data/hovsg_poses/00824-Dd4bFSTQ8gi.txt")
p.add_argument("--pca", default=os.path.join(atlas_sim.ROOT, "third_party", "atlas", "models", "ipca_coco_indoor_24.pt"))
p.add_argument("--local-map-radius", type=float, default=5.0,
               help="submaps within this distance stay on the GPU; paper Table 2: R_map = 10 m (code default 5 m)")
p.add_argument("--table6-runs", nargs="+", default=["2m:2", "5m:5", "none:1e9"],
               help="name:submap_distance[:local_map_radius[:densify_scope]]; A95 test: none_remap:2:1e9:submap = 2 m "
                    "submaps that are never offloaded, densified against the current submap only")
p.add_argument("--out", default="outputs/repro")
args = p.parse_args()
PARTS = set(args.parts)
ALL = "all" in PARTS
want = lambda k: ALL or k in PARTS
os.makedirs(args.out, exist_ok=True)
RES = json.load(open(os.path.join(args.out, "repro.json"))) if os.path.exists(os.path.join(args.out, "repro.json")) else {}
RES["paper"] = {"table6_gb": {"2m": 9.68, "5m": 12.51, "none": 16.32}, "time_per_frame_s": 0.21,
                "render_outdoor": {"psnr": 20.69, "ssim": 0.80, "rmse_m": 0.33, "mIoU_2d": 0.30},
                "seg3d_scannet": {"mIoU": 0.15, "mAcc": 0.27, "F-mIoU": 0.16, "memory_gb": 26.67},
                "fig15": "linear in N; > 1 s at 1e7 Gaussians (RTX 4000 Ada SFF)",
                "rstar_claim": "~370k of ~2.5M Gaussians (14.8%) inside r*"}


def save():
    json.dump(RES, open(os.path.join(args.out, "repro.json"), "w"), indent=1)


GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
RES["gpu"] = GPU
print("GPU:", GPU, flush=True)


# =====================================================================================================================
# r* (Eq. 4) and the collision probability of one Gaussian (closed form of a 3D noncentral chi CDF)
def p_collision(d, sigma, c=1.5, r0=0.7, xp=np):
    """P(||Z|| <= c r0), Z ~ N(mean at distance d, s^2 I3), s^2 = sigma^2 + r0^2 (paper Eq. 2-3, before the bound).
    3D closed form: P(||W|| <= a), W ~ N(m e, I) = Phi(a-m) - Phi(-a-m) - (phi(a-m) - phi(a+m)) / m."""
    s = xp.sqrt(sigma ** 2 + r0 ** 2)
    a, m = c * r0 / s, (d / s).clip(min=1e-6) if xp is torch else np.maximum(d / s, 1e-6)
    if xp is np:
        from scipy.stats import norm
        Phi, phi = norm.cdf, norm.pdf
    else:
        Phi = lambda x: 0.5 * (1 + torch.erf(x / math.sqrt(2)))
        phi = lambda x: torch.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)
    return Phi(a - m) - Phi(-a - m) - (phi(a - m) - phi(a + m)) / m


def r_star(n, sigma_avg, rho=1250.0, delta=1e-3, c=1.5, r0=0.7):
    """Smallest r with (n - 4/3 pi r^3 rho) * P(collision at distance r) <= delta (paper Eq. 4), by bisection."""
    f = lambda r: max(n - 4 / 3 * math.pi * r ** 3 * rho, 0) * float(p_collision(r, sigma_avg, c, r0)) - delta
    lo, hi = 0.0, 50.0
    if f(hi) > 0:
        return float("inf")
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return hi


if want("rstar"):
    from scipy.stats import ncx2
    # check the closed form against scipy's noncentral chi-square once
    for d, sg in [(0.5, 0.05), (1.5, 0.1), (3.0, 0.02)]:
        s2 = sg ** 2 + 0.49
        ref = ncx2.cdf((1.5 * 0.7) ** 2 / s2, 3, d ** 2 / s2)
        assert abs(ref - p_collision(d, sg)) < 1e-6, (d, sg, ref, p_collision(d, sg))
    RES["rstar"] = {f"n={n:.0e} sigma={sg}": {"table2 (c 1.5, delta 1e-3)": round(r_star(n, sg), 3),
                                              "fig7 small (c 1, delta 0.838)": round(r_star(n, sg, delta=0.838, c=1.0), 3),
                                              "fig7 large (c 1, delta 1e-4)": round(r_star(n, sg, delta=1e-4, c=1.0), 3)}
                    for n in (2.5e6, 1e7) for sg in (0.02, 0.05)}
    print("r*:", json.dumps(RES["rstar"], indent=1), flush=True)
    save()

# =====================================================================================================================
if want("fig15"):
    """Brute-force GPU check of a 140-point, 5 m trajectory against N Gaussians (no r* culling = the paper's figure),
    and the same with r* culling (only Gaussians within r* of the trajectory are scored)."""
    torch.manual_seed(0)
    traj = torch.stack([torch.linspace(0, 5, 140), torch.zeros(140), torch.zeros(140)], 1).cuda()
    out = []
    for n in [int(x) for x in (1e5, 3e5, 1e6, 3e6, 1e7, 2e7)]:
        try:
            side = (n / 1250.0) ** (1 / 3)                               # density rho = 1250 / m^3 (Table 2)
            pts = (torch.rand(n, 3, device="cuda") - 0.5) * side + torch.tensor([2.5, 0, 0], device="cuda")
            sig = torch.full((n,), 0.03, device="cuda")

            def check(cull):
                tot = torch.zeros(140, device="cuda")
                for i in range(0, 140, 10):                              # 10 trajectory points at a time (memory)
                    d = torch.cdist(traj[i:i + 10], pts)                 # (10, n)
                    pc = p_collision(d, sig[None], xp=torch)
                    if cull is not None:
                        pc = torch.where(d <= cull, pc, torch.zeros_like(pc))
                    tot[i:i + 10] = pc.sum(1)                            # union bound per trajectory point
                return bool((tot > 1e-3).any())

            ts = {}
            for name, cull in (("all", None), ("within r*", r_star(n, 0.03))):
                check(cull)
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(3):
                    check(cull)
                torch.cuda.synchronize()
                ts[name] = round((time.time() - t0) / 3 * 1000, 1)
            out.append({"gaussians": n, "ms_all": ts["all"], "ms_r*": ts["within r*"]})
            print("fig15", out[-1], flush=True)
            del pts, sig
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            out.append({"gaussians": n, "ms_all": None, "note": "out of memory"})
            torch.cuda.empty_cache()
    RES["fig15"] = out
    save()

# =====================================================================================================================
NEED_MAP = any(want(k) for k in ("table6", "time", "render", "seg2d", "seg3d", "fig12"))
if NEED_MAP:
    from atlas_sim.habitat_env import HabitatEnv
    from atlas_sim.mapper import AtlasMapper
    from atlas_sim.semantics import set_vocabulary
    from core.language_features import LanguageFeaturesManager
    from diff_gaussian_rasterization import GaussianRasterizer as Renderer
    from diff_gaussian_rasterization_multi import GaussianRasterizer as RendererMulti
    from utils.slam_external import calc_ssim
    from utils.slam_helpers import transformed_params2depthplussilhouette, transformed_params2rendervar

    SD = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "hm3d")
    split = next(sp for sp in ("val", "minival") if os.path.isdir(os.path.join(SD, sp, args.scene)))
    env = HabitatEnv(glob.glob(os.path.join(SD, split, args.scene, "*.basis.glb"))[0], seed=0, semantic=True,
                     dataset_config=glob.glob(os.path.join(SD, split, f"hm3d_annotated_{split}_basis.scene_dataset_config.json"))[0])
    objs = json.load(open(f"data/targets/{args.scene}_objects.json"))
    SKIP = {"unknown", "wall", "floor", "ceiling", "door frame", "window frame", "beam"}   # structure: scored apart
    cats = sorted({o["category"] for o in objs} - {"unknown"})
    id2cat = {o["id"]: cats.index(o["category"]) for o in objs if o["category"] in cats}

    INTR, W, H = env.intrinsics, env.width, env.height        # camera model the mapper is given
    if args.trajectory == "hovsg":
        # The paper's Table 6 data: "following the method in [9] (HOV-SG) to generate ground truth observations and
        # poses". HOV-SG publishes its recorded 00824 camera poses (hovsg/data/hm3dsem/metadata/poses, 2,253 frames)
        # and renders them at 1080x720, Habitat's default 90 deg HFOV; ATLAS resizes every image to 320x240
        # (Table 2). So: render at 1080x720, resize to 320x240 (area for RGB, nearest for depth / ids), and give the
        # mapper the resized intrinsics (fx = 540*320/1080 = 160, fy = 540*240/720 = 180).
        import cv2
        from scipy.spatial.transform import Rotation
        assert set(args.parts) <= {"table6", "time"}, "--trajectory hovsg: Table 6 / time only (other parts use env's camera)"
        P = np.loadtxt(args.hovsg_poses).reshape(-1, 4, 4)
        hi = HabitatEnv(glob.glob(os.path.join(SD, split, args.scene, "*.basis.glb"))[0], width=1080, height=720,
                        hfov=90.0, seed=0, semantic=True,
                        dataset_config=glob.glob(os.path.join(SD, split, f"hm3d_annotated_{split}_basis.scene_dataset_config.json"))[0])
        f0 = hi.intrinsics[0]
        INTR, W, H = (f0 * 320 / 1080, f0 * 240 / 720, 160.0, 120.0), 320, 240
        frames = []
        for T in P[:args.max_frames]:
            rgb, depth, c2w = hi.observe_at_sensor_pose(T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat())
            sem = hi.semantic_frame()
            frames.append((cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA),
                           cv2.resize(depth, (320, 240), interpolation=cv2.INTER_NEAREST), c2w,
                           cv2.resize(sem.astype(np.int32), (320, 240), interpolation=cv2.INTER_NEAREST).astype(np.int64)))
        hi.close()
        path_len = float(np.linalg.norm(np.diff(P[:len(frames), :3, 3], axis=0), axis=1).sum())
        RES["trajectory"] = {"source": "HOV-SG recorded poses (" + os.path.basename(args.hovsg_poses) + ")",
                             "frames": len(frames), "path_m": round(path_len, 1), "render": "1080x720 HFOV 90 -> 320x240",
                             "intrinsics_320x240": [round(x, 2) for x in INTR],
                             "navigable_area_m2": round(float(env.sim.pathfinder.navigable_area), 1)}
        print("trajectory:", RES["trajectory"], flush=True)

    if args.trajectory == "ours":
        # --- deterministic coverage trajectory ----------------------------------------------------------------------
        env.sim.pathfinder.seed(123)
        cand = np.array([env.sim.pathfinder.get_random_navigable_point() for _ in range(3000)])
        cand = cand[np.abs(cand[:, 1] - np.median(cand[:, 1])) < 0.5]                        # the (single) floor
        wps = [cand[0]]
        for _ in range(args.waypoints - 1):                                                  # farthest-point spread
            d = np.min(np.linalg.norm(cand[:, None, [0, 2]] - np.array(wps)[None, :, [0, 2]], axis=2), axis=1)
            wps.append(cand[int(np.argmax(d))])
        order, left = [0], list(range(1, len(wps)))                                          # nearest-neighbour tour
        while left:
            j = min(left, key=lambda k: env.geodesic(wps[order[-1]], wps[k]))
            order.append(j)
            left.remove(j)
        frames = []
        rgb, depth, c2w = env.reset(wps[order[0]], yaw_deg=0)

        def grab():
            frames.append((rgb, depth, c2w, env.semantic_frame().copy()))

        for wi in order:
            goal = wps[wi]
            for _ in range(300):
                a = env.next_action(goal)
                if a is None or a == "unreachable" or len(frames) >= args.max_frames:
                    break
                rgb, depth, c2w = env.step(a)
                grab()
            for _ in range(36):                                                               # 360 deg look-around
                if len(frames) >= args.max_frames:
                    break
                rgb, depth, c2w = env.step("turn_left")
                grab()
        path_len = float(sum(np.linalg.norm(frames[i + 1][2][:3, 3] - frames[i][2][:3, 3]) for i in range(len(frames) - 1)))
        RES["trajectory"] = {"frames": len(frames), "waypoints": len(wps), "path_m": round(path_len, 1),
                             "navigable_area_m2": round(float(env.sim.pathfinder.navigable_area), 1)}
        print("trajectory:", RES["trajectory"], flush=True)

    lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=args.pca, region_rel_th=0.3)
    fx, fy, cx, cy = INTR

    def param_bytes(prm):
        return sum(v.numel() * v.element_size() for v in prm.values() if torch.is_tensor(v) and v.is_cuda)

    def total_gaussians(m):
        local = set(int(i) for i in np.atleast_1d(m.submap_manager.local_submaps))
        off = sum(s.params["means3D"].shape[0] for i, s in enumerate(m.submap_manager.submaps)
                  if i not in local and s.params is not None)
        return int(m.params["means3D"].shape[0]) + int(off)

    def run_map(submap_distance, keep=False, eval_every=0, radius=None, scope="loaded"):
        """Map every frame; returns stats (+ the mapper if keep). eval_every > 0: render checks on the way."""
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        radius = args.local_map_radius if radius is None else radius
        m = AtlasMapper(INTR, W, H, pca_path=args.pca, local_map_radius=radius, densify_scope=scope,
                        submap_distance=submap_distance, max_frames=len(frames) + 5, lfm=lfm)
        times, mem, n_local, n_total, ev = [], [], [], [], []
        dev_used = []        # whole-device use (CUDA context + allocator cache + everything): what nvidia-smi shows
        try:
            for k, (rgb_, depth_, c2w_, sem_) in enumerate(frames):
                if eval_every and k > 0 and k % eval_every == 0:        # held-out: this pose BEFORE it is mapped
                    ev.append(("next", k, render_metrics(m, rgb_, depth_, c2w_, sem_)))
                torch.cuda.synchronize()
                t0 = time.time()
                m.step(rgb_, depth_, c2w_)
                torch.cuda.synchronize()
                times.append(time.time() - t0)
                if eval_every and k % eval_every == 0:                  # train view: the frame just mapped
                    ev.append(("train", k, render_metrics(m, rgb_, depth_, c2w_, sem_)))
                if k % 10 == 0:
                    free_, tot_ = torch.cuda.mem_get_info()
                    dev_used.append((tot_ - free_) / 2 ** 30)
                    mem.append(torch.cuda.memory_allocated() / 2 ** 30)
                    n_local.append(int(m.params["means3D"].shape[0]))
                    n_total.append(total_gaussians(m))
                if k % 200 == 0:
                    print(f"   frame {k}/{len(frames)}  {np.median(times[-50:]):.2f} s/frame  alloc {mem[-1]:.2f} GB  "
                          f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB  gaussians local {n_local[-1]} "
                          f"total {n_total[-1]}  submaps {len(m.submap_manager.submaps)}", flush=True)
            st = {"ok": True, "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                  "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
                  "device_used_max_gb": round(max(dev_used), 2), "local_map_radius_m": radius,
                  "submap_distance_m": submap_distance, "densify_scope": scope,
                  "map_params_on_gpu_gb_end": round(param_bytes(m.params) / 2 ** 30, 3),
                  "time_per_frame_s_median": round(float(np.median(times)), 3),
                  "time_per_frame_s_mean": round(float(np.mean(times)), 3),
                  "gaussians_on_gpu_max": max(n_local), "gaussians_total_end": n_total[-1],
                  "submaps": len(m.submap_manager.submaps), "mem_trace_gb": [round(x, 2) for x in mem],
                  "gaussians_local_trace": n_local, "gaussians_total_trace": n_total}
        except torch.cuda.OutOfMemoryError:
            st = {"ok": False, "note": f"out of memory at frame {k}", "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
            m = None
            torch.cuda.empty_cache()
        if ev:
            st["render_eval"] = ev
        return st, (m if keep else None)

    # --- renders from the map at a world pose: colour, depth, silhouette, features --------------------------------
    def render_all(m, c2w_):
        rel_c2w = np.linalg.inv(m.first_cam2world) @ c2w_
        w2c = torch.from_numpy(np.linalg.inv(rel_c2w)).cuda().float()
        with torch.no_grad():
            mm = m.params["means3D"].detach()
            mm = (w2c @ torch.cat([mm, torch.ones_like(mm[:, :1])], 1).T).T[:, :3]
            tg = {"means3D": mm, "unnorm_rotations": m.params["unnorm_rotations"].detach()}
            im, _, _ = Renderer(raster_settings=m.cam)(**transformed_params2rendervar(m.params, tg))
            ds, _, _ = Renderer(raster_settings=m.cam)(**transformed_params2depthplussilhouette(m.params, torch.eye(4, device="cuda"), tg))
            scales = torch.exp(torch.tile(m.params["log_scales"], (1, 3)))
            feats = []
            for i in range(0, m.pca_dim, 12):
                f, _, _ = RendererMulti(raster_settings=m.cam)(
                    means3D=tg["means3D"], colors_precomp=m.params["features"][:, i:i + 12].contiguous(),
                    rotations=F.normalize(tg["unnorm_rotations"]), opacities=torch.sigmoid(m.params["logit_opacities"]),
                    scales=scales, means2D=torch.zeros_like(m.params["means3D"]) + 0)
                feats.append(f)
        return im.clamp(0, 1), ds[0], ds[1], torch.cat(feats, 0)

    EMB = None

    def class_embeddings():
        global EMB
        if EMB is None:
            set_vocabulary(lfm, cats[0], cats[1:])
            EMB = lfm.clipdino.model.clip_backbone.decode_head.class_embeddings[1:].float()   # rows follow `cats`
        return EMB

    V = torch.tensor(torch.load(args.pca, map_location="cpu", weights_only=False)["V"]).cuda().float()
    MEAN = torch.tensor(torch.load(args.pca, map_location="cpu", weights_only=False)["mean"]).cuda().float()

    def decode_classes(f24):                       # (N, 24) -> class index (N,)
        x = F.normalize(f24 @ V + MEAN, dim=1)
        return (x @ class_embeddings().T).argmax(1)

    def render_metrics(m, rgb_, depth_, c2w_, sem_):
        if m.first:
            return None
        im, d, sil, feat = render_all(m, c2w_)
        gt = torch.from_numpy(rgb_).cuda().float().permute(2, 0, 1) / 255
        cov = sil > 0.5
        mse = ((im - gt) ** 2).mean().item()
        gd = torch.from_numpy(depth_).cuda().float()
        ok = cov & (gd > 0) & (gd < 5)
        semc = np.vectorize(lambda i: id2cat.get(int(i), -1))(sem_)
        pred = decode_classes(feat.flatten(1).T).view(sem_.shape).cpu().numpy()
        return {"psnr": 10 * math.log10(1 / max(mse, 1e-10)), "ssim": float(calc_ssim(im, gt).item()),
                "rmse_m": float(torch.sqrt(((d - gd)[ok] ** 2).mean()).item()) if ok.any() else None,
                "coverage": float(cov.float().mean().item()),
                "seg": (semc, np.where(cov.cpu().numpy(), pred, -2))}

    # ------------------------------------------------------------------------------------------------------------
    if want("table6") or want("time"):
        RES["table6"] = {}
        for spec in args.table6_runs:
            name, *v = spec.split(":")
            sd, rad, scope = float(v[0]), (float(v[1]) if len(v) > 1 else None), (v[2] if len(v) > 2 else "loaded")
            print(f"== Table 6 run: submaps {name} (distance {sd}, radius {rad or args.local_map_radius}, densify {scope})", flush=True)
            st, _ = run_map(sd, radius=rad, scope=scope)
            RES["table6"][name] = st
            print(f"   -> {({k: v for k, v in st.items() if 'trace' not in k})}", flush=True)
            save()

    if any(want(k) for k in ("render", "seg2d", "seg3d", "fig12")):
        print("== map with 2 m submaps + render / segmentation checks", flush=True)
        RENDER = any(want(k) for k in ("render", "seg2d", "seg3d"))   # --parts fig12 alone skips the 2 m map
        st, m = run_map(2.0, keep=True, eval_every=25) if RENDER else ({"render_eval": []}, True)
        ev = st.pop("render_eval")
        agg = {}
        for kind in (("train", "next") if RENDER else ()):
            rows = [e for t, _, e in ev if t == kind and e is not None]
            agg[kind] = {"views": len(rows), "psnr": round(float(np.mean([r["psnr"] for r in rows])), 2),
                         "ssim": round(float(np.mean([r["ssim"] for r in rows])), 3),
                         "rmse_m": round(float(np.mean([r["rmse_m"] for r in rows if r["rmse_m"] is not None])), 3),
                         "coverage": round(float(np.mean([r["coverage"] for r in rows])), 3)}
            # 2D segmentation from the rendered map, over labelled, covered pixels; structure classes reported apart
            K = len(cats)
            inter, union, cnt = np.zeros(K), np.zeros(K), np.zeros(K)
            for r in rows:
                g, pr = r["seg"]
                msk = (g >= 0) & (pr >= 0)
                for k in np.unique(g[msk]):
                    gk, pk = (g == k) & msk, (pr == k) & msk
                    inter[k] += (gk & pk).sum()
                    union[k] += (gk | pk).sum()
                    cnt[k] += gk.sum()
            pres = cnt > 0
            iou = inter[pres] / np.maximum(union[pres], 1)
            objk = np.array([cats[k] not in SKIP for k in np.nonzero(pres)[0]])
            agg[kind]["seg2d"] = {"classes": int(pres.sum()), "mIoU": round(float(iou.mean()), 3),
                                  "mIoU_objects_only": round(float(iou[objk].mean()), 3) if objk.any() else None,
                                  "pixel_acc": round(float(inter.sum() / max(cnt.sum(), 1)), 3)}
        if RENDER:
            RES["render"] = agg
            RES["render_map"] = {k: v for k, v in st.items() if "trace" not in k}
            print("render:", json.dumps(agg, indent=1), flush=True)
            save()

        if want("seg3d") and m is not None:
            # ground truth points: back-project the semantic camera of every 5th frame (labelled pixels, depth < 5 m)
            P, L = [], []
            for rgb_, depth_, c2w_, sem_ in frames[::5]:
                v, u = np.mgrid[0:env.height:3, 0:env.width:3]
                z = depth_[::3, ::3]
                lab = np.vectorize(lambda i: id2cat.get(int(i), -1))(sem_[::3, ::3])
                ok = (z > 0.1) & (z < 5) & (lab >= 0)
                xyz = (c2w_ @ np.stack([(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok], np.ones(ok.sum())]))[:3].T
                P.append(xyz)
                L.append(lab[ok])
            P, L = np.concatenate(P), np.concatenate(L)
            from scipy.spatial import cKDTree
            tree = cKDTree(P)
            # every Gaussian of the map (GPU-resident + offloaded submaps), world frame, with its 24-d feature
            means, feats = [m.local_means_world()], [m.params["features"].detach()]
            local = set(int(i) for i in np.atleast_1d(m.submap_manager.local_submaps))
            for i, s in enumerate(m.submap_manager.submaps):
                if i in local or s.params is None:
                    continue
                mm = s.params["means3D"].detach().float().cuda()
                means.append((torch.from_numpy(s.anchor_h).float().cuda() @ torch.cat([mm, torch.ones_like(mm[:, :1])], 1).T).T[:, :3])
                feats.append(s.params["features"].detach().float().cuda())
            means, feats = torch.cat(means), torch.cat(feats)
            pred = torch.cat([decode_classes(feats[i:i + 200000]) for i in range(0, len(feats), 200000)]).cpu().numpy()
            dist, idx = tree.query(means.cpu().numpy(), distance_upper_bound=0.10)
            okk = np.isfinite(dist)
            g, pr = L[idx[okk]], pred[okk]
            K = len(cats)
            res3 = {}
            for name, keep_k in (("all classes", lambda k: True), ("objects only (no wall/floor/ceiling/frames)", lambda k: cats[k] not in SKIP)):
                ks = [k for k in np.unique(g) if keep_k(k)]
                inter = np.array([((g == k) & (pr == k)).sum() for k in ks])
                union = np.array([((g == k) | (pr == k)).sum() for k in ks])
                cnt = np.array([(g == k).sum() for k in ks])
                iou, acc, freq = inter / np.maximum(union, 1), inter / np.maximum(cnt, 1), cnt / cnt.sum()
                res3[name] = {"classes": len(ks), "mIoU": round(float(iou.mean()), 3), "mAcc": round(float(acc.mean()), 3),
                              "F-mIoU": round(float((freq * iou).sum()), 3)}
            # --- the same map scored with HOV-SG's ScanNet protocol (A96; what the paper's Table 4 follows, "[9]"):
            # hovsg/labels/label_constants.py SCANNET_LABELS_20 (+ background), application/eval/evaluate_sem_seg.py:
            # every GROUND-TRUTH point takes the majority label of its 5 nearest predicted points (BallTree kNN), and
            # wall / floor / door / window / background are ignored (ignore = [0, 1, 7, 8, 20]); hovsg/utils/metric.py.
            # Differences that remain: HM3D 00824, not the 5 ScanNet scenes; GT points are back-projected semantic-camera
            # pixels on a 2 cm grid instead of ScanNet mesh vertices; HM3D's categories are mapped to the 20 by hand.
            S20 = ["wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf", "picture",
                   "counter", "desk", "curtain", "refrigerator", "shower curtain", "toilet", "sink", "bathtub", "furniture"]
            TO20 = {"wall": "wall", "wall panel": "wall", "floor": "floor", "rug": "floor", "carpet": "floor",
                    "cabinet": "cabinet", "kitchen cabinet": "cabinet", "kitchen lower cabinet": "cabinet",
                    "bathroom cabinet": "cabinet", "wardrobe": "cabinet", "refrigerator cabinet": "cabinet",
                    "bed": "bed", "chair": "chair", "dining chair": "chair", "desk chair": "chair", "sofa chair": "chair",
                    "stool": "chair", "couch": "sofa", "sofa": "sofa", "table": "table", "dining table": "table",
                    "door": "door", "window": "window", "shelf": "bookshelf", "bookshelf": "bookshelf", "rack": "bookshelf",
                    "picture": "picture", "painting": "picture", "kitchen counter": "counter", "counter": "counter",
                    "desk": "desk", "curtain": "curtain", "shower curtain": "shower curtain", "refrigerator": "refrigerator",
                    "toilet": "toilet", "sink": "sink", "bathtub": "bathtub", "bench": "furniture", "podium": "furniture"}
            BG = len(S20)                                                   # id 20 = background / unmapped
            g20 = np.array([S20.index(TO20[cats[k]]) if cats[k] in TO20 else BG for k in range(len(cats))])[L]
            key = np.floor(P / 0.02).astype(np.int64)                       # ~mesh-vertex density: one point per 2 cm cell
            _, first = np.unique(key, axis=0, return_index=True)
            Pg, Gg = P[first], g20[first]
            set_vocabulary(lfm, S20[0], S20[1:])                            # CLIP prompts ["background", *S20]
            E = F.normalize(lfm.clipdino.model.clip_backbone.decode_head.class_embeddings.float(), dim=1)  # row 0 = background
            def dec20(f24):
                return (F.normalize(f24 @ V + MEAN, dim=1) @ E.T).argmax(1)
            p20 = torch.cat([dec20(feats[i:i + 200000]) for i in range(0, len(feats), 200000)]).cpu().numpy()
            p20 = np.where(p20 == 0, BG, p20 - 1)                           # background row -> id 20
            from sklearn.neighbors import BallTree
            _, nn = BallTree(means.cpu().numpy()).query(Pg, k=5)
            votes = p20[nn]
            pg = np.array([np.bincount(v, minlength=BG + 1).argmax() for v in votes])
            keep = ~np.isin(Gg, [0, 1, 7, 8, BG])
            gk, pk = Gg[keep], pg[keep]
            ks = [k for k in range(BG) if (gk == k).any()]
            t = np.array([(gk == k).sum() for k in ks])
            nii = np.array([((gk == k) & (pk == k)).sum() for k in ks])
            nji = np.array([(pk == k).sum() for k in ks])
            iou = nii / np.maximum(t + nji - nii, 1)
            res3["hovsg_scannet20"] = {"classes": [S20[k] for k in ks], "points": int(keep.sum()),
                                       "mIoU": round(float(iou.mean()), 3), "mAcc": round(float((nii / t).mean()), 3),
                                       "F-mIoU": round(float((t * iou).sum() / t.sum()), 3),
                                       "pixel_acc": round(float(nii.sum() / t.sum()), 3),
                                       "per_class_iou": {S20[k]: round(float(x), 3) for k, x in zip(ks, iou)},
                                       "note": "HOV-SG ScanNet protocol on HM3D 00824 (A96)"}
            print("seg3d hovsg_scannet20:", res3["hovsg_scannet20"], flush=True)
            RES["seg3d"] = {"gaussians_scored": int(okk.sum()), "gaussians_total": int(len(okk)), **res3}
            print("seg3d:", RES["seg3d"], flush=True)
            save()
        if want("fig12") and m is not None:
            # Fig. 12: query -> ATLAS's own region nodes (submap.regions after set_task) -> the most relevant region ->
            # a standpoint 1.5-3 m away on walkable floor, facing it -> render the MAP there vs the simulator's image.
            import imageio.v2 as imageio
            # Two facts of ATLAS's code shape this (A67, A70):
            #  - region nodes are built when a submap is OFFLOADED (paper Sec. III.A.3), so a map without submaps has
            #    none (2nd run: every query skipped, nothing written) -> choose regions on the 2 m submap map;
            #  - render_all draws only GPU-resident Gaussians, and the chosen region usually sits in an offloaded
            #    submap (1st run: coverage 0.0) -> render on a second map built without submaps.
            QUERIES = ("sofa", "bed", "refrigerator", "toilet", "dining table", "fireplace")
            if m is True:                                   # --parts fig12 alone: build the 2 m map now
                _, m = run_map(2.0, keep=True)
            chosen = {}
            for q in QUERIES:
                m.set_task(q)
                regs = [(np.asarray(r[0]), float(r[1])) for s_ in m.submap_manager.submaps for r in (getattr(s_, "regions", None) or [])]
                print(f"fig12 {q}: {len(regs)} region nodes", flush=True)
                if regs:
                    chosen[q] = max(regs, key=lambda r: r[1])
            if not chosen:
                raise RuntimeError("fig12: no region nodes in the 2 m map; nothing to show")
            del m
            torch.cuda.empty_cache()
            _, m = run_map(1e9, keep=True)
            nav = [np.asarray(x) for x in env.navigable_samples(1500)]
            nav_a = np.array([habitat_to_atlas(x)[:2] for x in nav])
            tiles, f12 = [], []
            for q in QUERIES:
                if q not in chosen:
                    print(f"fig12 {q}: skipped (no region)", flush=True)
                    continue
                m.set_task(q)
                centre, rel = chosen[q]
                dd = np.linalg.norm(nav_a - centre[:2], axis=1)
                ok = np.flatnonzero((dd > 1.5) & (dd < 3.0))
                if len(ok) == 0:
                    print(f"fig12 {q}: skipped (no walkable standpoint 1.5-3 m away)", flush=True)
                    continue
                best = None
                for i in ok[:40]:                                  # the standpoint whose real view sees most of it
                    for yaw in range(0, 360, 15):
                        rgb_, depth_, c2w_ = env.reset(nav[i], yaw_deg=yaw)
                        fwd = c2w_[:3, 2][:2] / max(np.linalg.norm(c2w_[:3, 2][:2]), 1e-6)
                        to = (centre[:2] - c2w_[:2, 3]) / max(np.linalg.norm(centre[:2] - c2w_[:2, 3]), 1e-6)
                        if fwd @ to > 0.97 and (best is None or dd[i] < best[0]):
                            best = (dd[i], rgb_, depth_, c2w_)
                if best is None:
                    print(f"fig12 {q}: skipped (no view facing the region)", flush=True)
                    continue
                _, rgb_, depth_, c2w_ = best
                im, d, sil, _ = render_all(m, c2w_)
                rim = (im.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                gt = torch.from_numpy(rgb_).cuda().float().permute(2, 0, 1) / 255
                psnr = 10 * math.log10(1 / max(((im - gt) ** 2).mean().item(), 1e-10))
                near = sorted(objs, key=lambda o: np.linalg.norm(np.asarray(o["center"][:2]) - centre[:2]))
                near = [o["category"] for o in near if o["category"] not in SKIP][:3]
                f12.append({"query": q, "region_relevancy": round(rel, 3), "region_xy": centre[:2].round(2).tolist(),
                            "nearest_labelled_objects": near, "standpoint_m": round(float(best[0]), 2),
                            "psnr": round(psnr, 2), "coverage": round(float((sil > 0.5).float().mean()), 3)})
                tiles.append(np.hstack([rim, rgb_]))
                print("fig12", f12[-1], flush=True)
            m.set_task("sofa")
            RES["fig12"] = f12
            save()
            if not tiles or max(x["coverage"] for x in f12) < 0.2:
                raise RuntimeError(f"fig12: no usable render (tiles {len(tiles)}, coverage {[x['coverage'] for x in f12]})")
            imageio.imwrite(os.path.join(args.out, "fig12_render_vs_real.jpg"), np.vstack(tiles), quality=88)
    env.close()

# =====================================================================================================================
# report + plots (CPU)
L = ["# Reproducing ATLAS (arXiv 2502.20386v2) in simulation, HM3D 00824", "",
     f"GPU used: {RES.get('gpu')} (paper's robot: RTX 4000 Ada SFF, 20 GB). Trajectory: {RES.get('trajectory')}.", "",
     "| paper result | paper | ours | comparable? |", "|---|---|---|---|"]
t6 = RES.get("table6", {})
for k in t6:
    if k in t6:
        x = t6[k]
        L.append(f"| Table 6 GPU memory, {k} submaps | {RES['paper']['table6_gb'].get(k.split('_')[0], '-')} GB | "
                 + (f"{x.get('device_used_max_gb', '-')} GB whole GPU, {x['peak_alloc_gb']} GB PyTorch peak ({x['gaussians_total_end']:,} Gaussians, "
                     f"{x['gaussians_on_gpu_max']:,} max on GPU, {x['submaps']} submaps)"
                    if x.get("ok") else x.get("note")) + " | verdict in docs/claims.md |")
if "2m" in t6 and t6["2m"].get("ok"):
    L.append(f"| Table 4 time per frame | 0.21 s (ScanNet) | {t6['2m']['time_per_frame_s_median']} s median | yes (same pipeline, different GPU) |")
if "render" in RES:
    for kind in ("train", "next"):
        x = RES["render"][kind]
        L.append(f"| render quality, {kind} views | PSNR 20.69, SSIM 0.80, RMSE 0.33 m (outdoor) | PSNR {x['psnr']}, SSIM {x['ssim']}, "
                 f"RMSE {x['rmse_m']} m, coverage {x['coverage']} | metric yes, scene no |")
        L.append(f"| 2D mIoU from map renders, {kind} | 0.30 (5 outdoor classes) | {x['seg2d']['mIoU']} ({x['seg2d']['classes']} classes; objects only "
                 f"{x['seg2d']['mIoU_objects_only']}) | metric yes, classes no |")
if "seg3d" in RES:
    for name in ("all classes", "objects only (no wall/floor/ceiling/frames)", "hovsg_scannet20"):
        if name not in RES["seg3d"]:
            continue
        x = RES["seg3d"][name]
        x = {**x, "classes": len(x["classes"]) if isinstance(x["classes"], list) else x["classes"]}
        L.append(f"| 3D segmentation (Table 4 left), {name} | 0.15 / 0.27 / 0.16 (ScanNet) | {x['mIoU']} / {x['mAcc']} / {x['F-mIoU']} "
                 f"({x['classes']} classes) | metric yes, dataset no (ScanNet needs a licence) |")
if "fig15" in RES:
    f15 = [x for x in RES["fig15"] if x.get("ms_all")]
    if len(f15) > 1:
        sl = np.polyfit(np.log10([x["gaussians"] for x in f15]), np.log10([x["ms_all"] for x in f15]), 1)[0]
        L.append(f"| Fig. 15 collision check vs N | linear, > 1 s at 1e7 | log-log slope {sl:.2f}; "
                 + ", ".join(f"{x['gaussians']:.0e}: {x['ms_all']} ms (r* culled {x['ms_r*']} ms)" for x in f15) + " | yes (our GPU) |")
if "fig12" in RES:
    L.append("| Fig. 12 render of the most relevant region | qualitative | " + "; ".join(
        f"{x['query']}: region beside {', '.join(x['nearest_labelled_objects'])} (PSNR {x['psnr']})" for x in RES["fig12"])
        + " (`fig12_render_vs_real.jpg`, left map / right real) | yes, qualitatively |")
if "rstar" in RES:
    L.append(f"| Eq. 4 r* (Table 2 values) | not stated | {RES['rstar']} | computed |")
L += ["", "Not reproducible here: Table 3 (real robot; our simulated competitive ratio is in Part 1), Table 5 (needs the "
      "authors' robot logs with LiDAR ground truth), Table 4 on ScanNet itself (licence), Table 4 baselines "
      "(ConceptGraphs, HOV-SG, ConceptFusion: separate systems)."]
open(os.path.join(args.out, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L), flush=True)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if t6:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for k, col in (("2m", "#2a78d6"), ("5m", "#1baf7a"), ("none", "#eb6834"), ("none_remap", "#8a5cc7")):
            if t6.get(k, {}).get("ok"):
                tr = t6[k]["mem_trace_gb"]
                ax[0].plot(np.arange(len(tr)) * 10, tr, color=col, label=f"{k} submaps (peak {t6[k]['peak_alloc_gb']} GB; paper {RES['paper']['table6_gb'].get(k.split('_')[0], '-')})")
                ax[1].plot(np.arange(len(tr)) * 10, t6[k]["gaussians_local_trace"], color=col, label=f"{k}: on GPU")
        if t6.get("2m", {}).get("ok"):
            ax[1].plot(np.arange(len(t6['2m']["gaussians_total_trace"])) * 10, t6["2m"]["gaussians_total_trace"], color="#151a24", ls="--", label="total in map (2m)")
        ax[0].axhline(20, color="#c0353f", ls=":", lw=1)
        ax[0].text(5, 20.3, "robot GPU: 20 GB (RTX 4000 Ada SFF)", color="#c0353f", fontsize=8)
        ax[0].set_ylabel("GPU memory allocated (GB)")
        ax[1].set_ylabel("Gaussians")
        for a in ax:
            a.set_xlabel("frame")
            a.legend(frameon=False, fontsize=8)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)  # list indexing needs matplotlib >= 3.4 (HPC env is older)
        fig.suptitle("Table 6 reproduction: submapping keeps GPU memory flat (HM3D 00824, mapping only)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "table6.png"), dpi=120)
    if RES.get("fig15"):
        f15 = [x for x in RES["fig15"] if x.get("ms_all")]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.loglog([x["gaussians"] for x in f15], [x["ms_all"] for x in f15], "o-", color="#eb6834", label="all Gaussians (paper's Fig. 15)")
        ax.loglog([x["gaussians"] for x in f15], [x["ms_r*"] for x in f15], "o-", color="#2a78d6", label="only within r* (Eq. 4)")
        ax.axhline(1000, color="#888", ls=":", lw=1)
        ax.set_xlabel("number of Gaussians")
        ax.set_ylabel("time per 5 m / 140-point check (ms)")
        ax.legend(frameon=False, fontsize=8)
        ax.set_title(f"Fig. 15 reproduction ({RES.get('gpu')})", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig15.png"), dpi=120)
except Exception as e:
    print("plot error:", e)
