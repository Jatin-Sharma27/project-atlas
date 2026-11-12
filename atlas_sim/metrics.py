"""Ground-truth measurements (Round 4, ours): the test scenes have no object labels, so targets were hand-labelled
(scripts/label_targets.py -> data/targets/<scene>.json, ATLAS world coordinates, z up)."""
import json

import numpy as np

SUCCESS_RADIUS = 2.0   # m, agent-to-object distance on the floor plane counted as "found it"


class GroundTruth:
    def __init__(self, label_file, task):
        labels = json.load(open(label_file))
        if task not in labels:
            raise KeyError(f"no ground-truth label for '{task}' in {label_file} (have: {sorted(labels)})")
        self.pts = np.asarray(labels[task], dtype=float)          # (N, 3) instances / points on the object

    def dist_xy(self, pos_xy):
        return float(np.min(np.linalg.norm(self.pts[:, :2] - np.asarray(pos_xy)[None], axis=1)))

    def project(self, c2w, depth, intrinsics, occlusion_tol=0.10):
        """Pixels (u, v) of labelled points that are in view and not hidden behind something.
        The rendered surface at that pixel must not be more than `occlusion_tol` in front of the point: a wall-mounted
        TV seen from the other side of its wall is only ~0.1-0.2 m behind the wall surface, so 0.35 m (first version)
        counted it as visible (docs/engineering_log.md, A42)."""
        fx, fy, cx, cy = intrinsics
        h, w = depth.shape
        w2c = np.linalg.inv(c2w)
        out = []
        for p in self.pts:
            x, y, z = (w2c @ np.append(p, 1.0))[:3]
            if z < 0.2:
                continue
            u, v = int(round(fx * x / z + cx)), int(round(fy * y / z + cy))
            if 0 <= u < w and 0 <= v < h:
                d = depth[max(0, v - 2):v + 3, max(0, u - 2):u + 3]
                d = d[d > 0]
                if d.size and np.median(d) >= z - occlusion_tol:   # nothing (thicker than tol) in front of it
                    out.append((u, v))
        return out

    def shortest_path(self, env, start_hab):
        """Geodesic length from the start to the nearest walkable point by any instance (for SPL)."""
        best = np.inf
        for p in self.pts:
            goal = env.snap_goal(p[:2])
            if goal is not None:
                best = min(best, env.geodesic(start_hab, goal))
        return float(best)


def clip_at(rel, uv, radius=6):
    """Max relevancy in a small window around a pixel."""
    u, v = uv
    h, w = rel.shape
    return float(rel[max(0, v - radius):min(h, v + radius + 1), max(0, u - radius):min(w, u + radius + 1)].max())


def clip_top1_hit(rel, uvs, radius_px=30):
    """Does the single most relevant pixel lie on (near) a visible labelled target?"""
    v, u = np.unravel_index(np.argmax(rel), rel.shape)
    return any(abs(u - tu) <= radius_px and abs(v - tv) <= radius_px for tu, tv in uvs)
