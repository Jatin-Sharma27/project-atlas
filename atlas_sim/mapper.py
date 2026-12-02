"""ATLAS mapping without ROS: language-embedded Gaussian splatting with submaps and region clustering.

Port of `ActiveGS.rgb_aligned_depth_odom_callback` (atlasnav, active_3dgs/src/core/active_gs.py) as a plain
`step(rgb, depth, cam2world)` call, ground-truth-pose branch (`use_gt_poses=True`, as on the robot).
The Gaussian-splatting math, submap manager, clustering and region extraction are ATLAS's own (vendored).
Changes from upstream are marked "PORT:".
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

import atlas_sim  # noqa: F401  (puts vendored ATLAS modules on sys.path)
from core.global_planner import GlobalPlanner
from core.language_features import LanguageFeaturesManager
from core.submap import SubmapManager
from diff_gaussian_rasterization import GaussianRasterizer as Renderer
from diff_gaussian_rasterization_multi import GaussianRasterizer as RendererMulti
from utils.keyframe_selection import keyframe_selection_overlap
from utils.recon_helpers import setup_camera
from utils.slam_external import build_rotation, calc_ssim, prune_gaussians
from utils.slam_helpers import (l1_loss_v1, matrix_to_quaternion, transform_to_frame,
                                transformed_params2depthplussilhouette, transformed_params2rendervar)

FEAT_CHUNK = 12   # the multi-channel rasterizer is compiled with NUM_CHANNELS=12

# Mapping hyper-parameters from atlasnav active_3dgs/config/active_gs_robot.py
SLAM = dict(
    mapping_iters=10, keyframe_every=5, mapping_window_size=5, scene_radius_depth_ratio=2,
    sil_thres=0.5, loss_weights=dict(im=0.5, depth=1.0),
    lrs=dict(means3D=0.0001, rgb_colors=0.0025, unnorm_rotations=0.001, logit_opacities=0.05, log_scales=0.001,
             cam_unnorm_rots=0.0, cam_trans=0.0, old_means3D=0.0, update_means3D=0.0, noupdate_means3D=0.0,
             nochange_means3D=0.0, grad_means3D=0.0, ground_labels=0.0, submap_id=0.0, features=0.01, relevancy=0.0),
    pruning=dict(start_after=0, remove_big_after=0, stop_after=4, prune_every=4, removal_opacity_threshold=0.005,
                 final_removal_opacity_threshold=0.005, reset_opacities=False, reset_opacities_every=500),
)


class AtlasMapper:
    def __init__(self, intrinsics, width, height, pca_path, pca_dim=24, max_depth=5.0, height_filter=1.0,
                 submap_distance=2.0, local_map_radius=6.0, region_rel_th=0.3, object_rel_th=0.5,
                 max_frames=3000, contrastive=False, lfm=None, densify_scope="loaded"):
        assert pca_dim % FEAT_CHUNK == 0, f"pca_dim must be a multiple of {FEAT_CHUNK}"
        self.W, self.H, self.pca_dim = width, height, pca_dim
        self.max_depth, self.height_filter, self.max_frames = max_depth, height_filter, max_frames
        # densify_scope (A95): "loaded" = upstream, new Gaussians only where ALL GPU-resident Gaussians leave the image
        # uncovered; "submap" = only the CURRENT submap's Gaussians count, so a revisit (new submap) is mapped again even
        # if older submaps still on the GPU cover it. Used only to test the Table 6 "no submaps" reading.
        assert densify_scope in ("loaded", "submap")
        self.densify_scope = densify_scope
        self.contrastive = contrastive   # Round 4 (ours): score task vs. indoor confusers, not only vs. background
        fx, fy, cx, cy = intrinsics
        self.K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device="cuda", dtype=torch.float32)

        # A LanguageFeaturesManager can be shared across episodes (loading CLIP-DINOiser takes ~20 s).
        self.lfm = lfm or LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=pca_dim,
                                                  data_path=pca_path, region_rel_th=region_rel_th)
        # PORT: cam2body = identity, we pass the camera pose directly (Habitat gives it exactly).
        self.submap_manager = SubmapManager(submap_distance=submap_distance, submap_size=10.0,
                                            cam2body=np.eye(4), local_map_radius=local_map_radius)
        self.global_planner = GlobalPlanner(grid_length=100, resolution=5,
                                            region_rel_th=region_rel_th, obj_rel_th=object_rel_th)
        self.first = True
        self.time_idx = 0
        self.keyframes = []
        self.gt_w2c = []
        self.last = {}   # latest frame's features etc. (for visualization / termination check)

    # --- task ---------------------------------------------------------------------------
    def set_task(self, task, words=None, drop=()):
        """Change the language target; re-scores every stored submap (ATLAS `set_task_cb`).
        words (Part 2 Step 4): the LLM's object words for an abstract task; CLIP scores them instead of the phrase."""
        from atlas_sim.semantics import confusers_for, negatives_for, set_vocabulary
        neg = (confusers_for(words, drop) if words else negatives_for(task)) if self.contrastive else ()
        self.vocabulary = set_vocabulary(self.lfm, task, neg, positives=words)
        if not self.first:
            self.lfm.recompute_submap_relevancy(self.submap_manager, self.first_cam2world)
            with torch.no_grad():
                self.params["relevancy"] = self.lfm.compute_relevancy_ptcloud(self.params["features"].detach())

    # --- one mapping update ---------------------------------------------------------------
    def step(self, rgb, depth, cam2world):
        color = torch.from_numpy(rgb).cuda().float().permute(2, 0, 1) / 255       # (3, H, W)
        depth = torch.from_numpy(depth).cuda().float()[None]                      # (1, H, W) meters
        depth[(depth > self.max_depth) | ~torch.isfinite(depth)] = 0              # paper: depth culled to 5 m
        pose_vec = np.concatenate([cam2world[:3, 3], Rotation.from_matrix(cam2world[:3, :3]).as_quat()])
        feat_img, feat_full = self.lfm.get_features(color)                        # (D, H, W), (512, H, W)

        if self.first:
            self.first_cam2world = cam2world
            self.submap_manager.set_global_first_pose(pose_vec)
            self.cam = setup_camera(self.W, self.H, self.K.cpu().numpy(), np.eye(4))
            self._init_params(color, depth, feat_img)
        else:
            self.time_idx += 1
        stamp = [self.time_idx, 0]

        # Submaps: load/unload around the camera, cluster submaps that were just unloaded.
        self.params, self.variables, self.map_idx, _ = self.submap_manager.update_local_map(
            stamp, pose_vec, self.params, self.variables)
        # PORT: skip clustering tiny submaps (briefly glimpsed); upstream asks for 100 clusters and would crash.
        for s in self.submap_manager.submaps:
            if s.updated and s.params is not None and s.params["means3D"].shape[0] < 4 * self.lfm.n_clusters:
                s.updated = False
        self.lfm.cluster_submaps(self.submap_manager, self.first_cam2world)

        # Pose relative to the first frame (SplaTAM convention), set directly (no tracking).
        rel_c2w = np.linalg.inv(self.first_cam2world) @ cam2world
        w2c = torch.from_numpy(np.linalg.inv(rel_c2w)).cuda().float()
        self.gt_w2c.append(w2c)
        with torch.no_grad():
            self.params["cam_unnorm_rots"][..., self.time_idx] = matrix_to_quaternion(w2c[:3, :3][None])
            self.params["cam_trans"][..., self.time_idx] = w2c[:3, 3]

        data = {"cam": self.cam, "im": color, "depth": depth, "feat_img": feat_img, "id": self.time_idx,
                "intrinsics": self.K, "w2c": torch.eye(4, device="cuda"), "submap_id": self.map_idx}
        if not self.first:
            self._add_new_gaussians(data)
        self._map(data)
        self._maybe_add_keyframe(color, depth, feat_img, w2c)
        self.first = False

        self.last = {"rgb": rgb, "feat_img": feat_img, "feat_full": feat_full, "depth": depth[0], "pose": cam2world}
        return self._planning_graph(cam2world[:3, 3])

    # --- planning graph (ATLAS GlobalPlanner) ---------------------------------------------
    def _planning_graph(self, cam_pos):
        self.submap_manager.gen_planning_graph()
        self.global_planner.update_map(self.submap_manager.submaps)
        means = self.local_means_world()
        # PORT: identity instead of first_cam2world. Submap regions from cluster_submaps() are already in world
        # coordinates; upstream applied first_cam2world to them a second time (docs/engineering_log.md, A7).
        return self.global_planner.global_planner_update(means, self.params["relevancy"].detach(),
                                                         self.submap_manager, cam_pos, np.eye(4))

    def all_means_relevancy(self, max_points=200000):
        """World positions + task relevancy of every Gaussian in the map: GPU-resident local map AND offloaded submaps
        (stored relative to their anchor pose). Subsampled to max_points. Returns numpy (N, 3), (N,)."""
        pts, rel = [self.local_means_world()], [self.params["relevancy"].detach()]
        local = set(int(i) for i in np.atleast_1d(self.submap_manager.local_submaps))
        for i, s in enumerate(self.submap_manager.submaps):
            if i in local or s.params is None:
                continue
            m = s.params["means3D"].detach().float().cuda()
            m = (torch.from_numpy(s.anchor_h).float().cuda() @ torch.cat([m, torch.ones_like(m[:, :1])], 1).T).T[:, :3]
            with torch.no_grad():
                r = self.lfm.compute_relevancy_ptcloud(s.params["features"].detach().float().cuda())
            pts.append(m)
            rel.append(r)
        pts, rel = torch.cat(pts), torch.cat(rel)
        if len(pts) > max_points:
            idx = torch.randperm(len(pts), device=pts.device)[:max_points]
            pts, rel = pts[idx], rel[idx]
        return pts.cpu().numpy(), rel.float().cpu().numpy()

    def local_means_world(self):
        m = self.params["means3D"].detach()
        m = torch.cat([m, torch.ones(m.shape[0], 1, device="cuda")], dim=1)
        return (torch.from_numpy(self.first_cam2world).float().cuda() @ m.T).T[:, :3]

    def render_view(self, cam2world):
        """Part 2 Step 5 ("imagine before driving", paper p. 13): render the robot's OWN Gaussian map (GPU-resident
        local map) from a world camera pose it has not visited. Only what the robot has mapped can appear; holes stay
        black. Returns (rgb uint8 HxWx3, silhouette HxW in [0, 1] = how much of each pixel the map covers)."""
        if self.first:
            return None, None
        rel_c2w = np.linalg.inv(self.first_cam2world) @ cam2world            # map params live in the first-camera frame
        w2c = torch.from_numpy(np.linalg.inv(rel_c2w)).cuda().float()
        with torch.no_grad():
            m = self.params["means3D"].detach()
            m = (w2c @ torch.cat([m, torch.ones_like(m[:, :1])], 1).T).T[:, :3]
            tg = {"means3D": m, "unnorm_rotations": self.params["unnorm_rotations"].detach()}   # isotropic: no rotation
            im, _, _ = Renderer(raster_settings=self.cam)(**transformed_params2rendervar(self.params, tg))
            ds, _, _ = Renderer(raster_settings=self.cam)(
                **transformed_params2depthplussilhouette(self.params, torch.eye(4, device="cuda"), tg))
        rgb = (im.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return rgb, ds[1].clamp(0, 1).cpu().numpy()

    def frame_relevancy(self):
        """Task relevancy of the latest camera frame from its compressed (PCA) features, HxW in [0, 1]."""
        return self.lfm.get_relevancy(self.last["feat_img"])[0]

    # --- Gaussian splatting (from atlasnav ActiveGS; unchanged math) ----------------------
    def _pointcloud(self, color, depth, feat, w2c, mask):
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        xs, ys = torch.meshgrid(torch.arange(self.W, device="cuda").float(),
                                torch.arange(self.H, device="cuda").float(), indexing="xy")
        z = depth[0].reshape(-1)
        pts = torch.stack(((xs.reshape(-1) - cx) / fx * z, (ys.reshape(-1) - cy) / fy * z, z), dim=-1)
        pts = (torch.inverse(w2c) @ torch.cat([pts, torch.ones_like(z)[:, None]], 1).T).T[:, :3]
        mean3_sq_dist = (z / ((fx + fy) / 2)) ** 2                                   # "projective" scale init
        cloud = torch.cat([pts, color.permute(1, 2, 0).reshape(-1, 3),
                           feat.permute(1, 2, 0).reshape(-1, self.pca_dim)], -1)
        return cloud[mask], mean3_sq_dist[mask]

    def _new_params(self, cloud, mean3_sq_dist, submap_id):
        n = cloud.shape[0]
        p = {
            "means3D": cloud[:, :3], "rgb_colors": cloud[:, 3:6],
            "unnorm_rotations": torch.tensor([1.0, 0, 0, 0], device="cuda").repeat(n, 1),
            "logit_opacities": torch.zeros(n, 1, device="cuda"),
            "log_scales": torch.log(torch.sqrt(mean3_sq_dist))[:, None],             # isotropic
            "features": cloud[:, 6:6 + self.pca_dim],
            "grad_means3D": torch.zeros(n, device="cuda"),
            "ground_labels": (cloud[:, 1] > self.height_filter).float(),   # y points down in the first-camera frame
            "submap_id": torch.full((n,), float(submap_id), device="cuda"),
        }
        return {k: torch.nn.Parameter(v.float().contiguous().requires_grad_(True)) for k, v in p.items()}

    def _init_params(self, color, depth, feat):
        mask = (depth[0] > 0).reshape(-1)
        cloud, sq = self._pointcloud(color, depth, feat, torch.eye(4, device="cuda"), mask)
        self.params = self._new_params(cloud, sq, 0)
        rots = torch.zeros(1, 4, self.max_frames, device="cuda")
        rots[:, 0] = 1
        self.params["cam_unnorm_rots"] = torch.nn.Parameter(rots.requires_grad_(True))
        self.params["cam_trans"] = torch.nn.Parameter(torch.zeros(1, 3, self.max_frames, device="cuda").requires_grad_(True))
        n = cloud.shape[0]
        self.variables = {k: torch.zeros(n, device="cuda") for k in
                          ["max_2D_radius", "means2D_gradient_accum", "denom", "timestep"]}
        self.variables["scene_radius"] = torch.max(depth) / SLAM["scene_radius_depth_ratio"]
        for k in ["update_means3D", "noupdate_means3D", "nochange_means3D", "relevancy"]:
            self.params[k] = torch.zeros(n, device="cuda")

    def _render_depth_sil(self, data):
        prm = self.params
        if self.densify_scope == "submap":
            n = prm["means3D"].shape[0]
            keep = prm["submap_id"].detach() == float(data["submap_id"])
            if not bool(keep.any()):        # a brand-new submap: nothing of it yet, so the whole frame is uncovered
                return torch.zeros(3, self.H, self.W, device="cuda")
            prm = {k: (v[keep] if v.shape[0] == n and k not in ("cam_unnorm_rots", "cam_trans") else v) for k, v in prm.items()}
        tg = transform_to_frame(prm, data["id"], gaussians_grad=False, camera_grad=False)
        rv = transformed_params2depthplussilhouette(prm, data["w2c"], tg)
        depth_sil, _, _ = Renderer(raster_settings=data["cam"])(**rv)
        return depth_sil

    def _add_new_gaussians(self, data):
        depth_sil = self._render_depth_sil(data)
        gt, rendered = data["depth"][0], depth_sil[0]
        err = torch.abs(gt - rendered) * (gt > 0)
        mask = (depth_sil[1] < SLAM["sil_thres"]) | ((rendered > gt) & (err > 50 * err.median()))
        mask = (mask & (gt > 0)).reshape(-1)
        if mask.sum() == 0:
            return
        w2c = torch.eye(4, device="cuda")
        w2c[:3, :3] = build_rotation(F.normalize(self.params["cam_unnorm_rots"][..., data["id"]].detach()))
        w2c[:3, 3] = self.params["cam_trans"][..., data["id"]].detach()
        cloud, sq = self._pointcloud(data["im"], data["depth"], data["feat_img"], w2c, mask)
        new = self._new_params(cloud, sq, data["submap_id"])
        n_new = cloud.shape[0]
        for k, v in new.items():
            self.params[k] = torch.nn.Parameter(torch.cat((self.params[k], v), 0).requires_grad_(True))
        n = self.params["means3D"].shape[0]
        for k in ["means2D_gradient_accum", "denom", "max_2D_radius"]:
            self.variables[k] = torch.zeros(n, device="cuda")
        self.variables["timestep"] = torch.cat((self.variables["timestep"],
                                                torch.full((n_new,), float(data["id"]), device="cuda")))

    def _loss(self, data):
        tg = transform_to_frame(self.params, data["id"], gaussians_grad=True, camera_grad=False)
        rv = transformed_params2rendervar(self.params, tg)
        rv["means2D"].retain_grad()
        im, radius, _ = Renderer(raster_settings=data["cam"])(**rv)
        self.variables["means2D"] = rv["means2D"]
        depth_sil, _, _ = Renderer(raster_settings=data["cam"])(
            **transformed_params2depthplussilhouette(self.params, data["w2c"], tg))
        depth = depth_sil[0:1]
        mask = ((data["depth"] > 0) & ~torch.isnan(depth)).detach()
        l_depth = torch.abs(data["depth"] - depth)[mask].mean()
        l_im = 0.8 * l1_loss_v1(im, data["im"]) + 0.2 * (1.0 - calc_ssim(im, data["im"]))
        seen = radius > 0
        self.variables["max_2D_radius"][seen] = torch.max(radius[seen], self.variables["max_2D_radius"][seen])
        self.variables["seen"] = seen
        w = SLAM["loss_weights"]
        return w["depth"] * l_depth + w["im"] * l_im

    def _feature_loss(self, data):
        # PORT: generalizes upstream's fixed 2x12 split to any multiple of 12 feature channels.
        tg = transform_to_frame(self.params, data["id"], gaussians_grad=False, camera_grad=False)
        scales = torch.exp(torch.tile(self.params["log_scales"], (1, 3)))
        rendered = []
        for i in range(0, self.pca_dim, FEAT_CHUNK):
            colors = self.params["features"][:, i:i + FEAT_CHUNK].contiguous()   # CUDA kernel assumes contiguous rows
            out, _, _ = RendererMulti(raster_settings=data["cam"])(
                means3D=tg["means3D"], colors_precomp=colors,
                rotations=F.normalize(tg["unnorm_rotations"]), opacities=torch.sigmoid(self.params["logit_opacities"]),
                scales=scales, means2D=torch.zeros_like(self.params["means3D"], requires_grad=True) + 0)
            if out.shape[0] != FEAT_CHUNK:
                raise RuntimeError(f"feature render returned {tuple(out.shape)} for colors {tuple(colors.shape)}, "
                                   f"features {tuple(self.params['features'].shape)}, renderer {RendererMulti.__module__}")
            rendered.append(out)
        feat = torch.cat(rendered, 0)
        ok = ~torch.isnan(feat)
        return F.l1_loss(feat[ok], data["feat_img"][ok])

    def _map(self, data):
        t = self.time_idx
        with torch.no_grad():
            w2c = torch.eye(4, device="cuda")
            w2c[:3, :3] = build_rotation(F.normalize(self.params["cam_unnorm_rots"][..., t].detach()))
            w2c[:3, 3] = self.params["cam_trans"][..., t].detach()
            sel = keyframe_selection_overlap(data["depth"], w2c, self.K, self.keyframes[:-1],
                                             SLAM["mapping_window_size"] - 2)
            if self.keyframes:
                sel.append(len(self.keyframes) - 1)
            sel.append(-1)   # current frame

        # Bookkeeping tensors reset to float zeros before building the optimizer, as upstream does: pruning
        # re-wraps every map tensor with requires_grad_(True), which fails on the bool masks set last round.
        n = self.params["means3D"].shape[0]
        for key in ["update_means3D", "noupdate_means3D", "nochange_means3D", "relevancy"]:
            self.params[key] = torch.zeros(n, device="cuda")
        self.params["old_means3D"] = self.params["means3D"].clone().detach()
        # Round 5 crash (A49): occasionally a map tensor arrives here as a non-leaf (built from other tensors with
        # grad tracking on), and Adam refuses it. Re-wrap it as a fresh leaf; the optimizer is rebuilt every call anyway.
        for k, v in list(self.params.items()):
            if not v.is_leaf:
                self.nonleaf_fixes = getattr(self, "nonleaf_fixes", 0) + 1
                print(f"    [mapper] '{k}' was a non-leaf tensor; re-wrapped (fix #{self.nonleaf_fixes})", flush=True)
                self.params[k] = torch.nn.Parameter(v.detach().requires_grad_(v.requires_grad))
        opt = torch.optim.Adam([{"params": [v], "name": k, "lr": SLAM["lrs"].get(k, 0.0)}
                                for k, v in self.params.items()], lr=0.0, eps=1e-15)
        iters = SLAM["mapping_iters"]
        for it in range(iters):
            k = sel[np.random.randint(len(sel))]
            d = data if k == -1 else {**data, "im": self.keyframes[k]["color"], "depth": self.keyframes[k]["depth"],
                                      "feat_img": self.keyframes[k]["feat_img"], "id": self.keyframes[k]["id"]}
            loss = self._loss(d)
            if it > iters - 10:   # language-feature loss on the last iterations (as upstream)
                self._feature_loss(d).backward()
            loss.backward()
            with torch.no_grad():
                self.params, self.variables = prune_gaussians(self.params, self.variables, opt, it, SLAM["pruning"])
                opt.step()
                opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            upd = torch.linalg.norm(self.params["means3D"] - self.params["old_means3D"], dim=1)
            pos = upd[upd > 0]
            if pos.numel() > 1:
                self.params["grad_means3D"][upd > 0] = pos
                m, s = pos.mean(), pos.std()
                self.params["update_means3D"] = upd > m + 0.5 * s
                self.params["noupdate_means3D"] = upd <= m - 0.5 * s
            self.params["nochange_means3D"] = (upd == 0).float()
            self.params["relevancy"] = self.lfm.compute_relevancy_ptcloud(self.params["features"].detach())
        del self.params["old_means3D"]
        # Per-iteration render temporaries; pruning doesn't resize them, and stale sizes break submap unloading.
        self.variables.pop("means2D", None)
        self.variables.pop("seen", None)

    def _maybe_add_keyframe(self, color, depth, feat_img, w2c):
        if self.time_idx == 0 or (self.time_idx + 1) % SLAM["keyframe_every"] == 0:
            self.keyframes.append({"id": self.time_idx, "est_w2c": w2c, "color": color, "depth": depth, "feat_img": feat_img})
