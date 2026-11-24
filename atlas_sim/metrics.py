"""Ground-truth measurements (Round 4, ours). Targets come from hand labels (test scenes: scripts/label_targets.py ->
data/targets/<scene>.json) or from dataset labels (MP3D: scripts/inspect_semantics.py -> <scene>_objects.json with
bounding boxes). All in ATLAS world coordinates, z up."""
import json
import os

import numpy as np

SUCCESS_RADIUS = 2.0   # m, distance from the agent to the object's FOOTPRINT on the floor plane counted as "found it"
ALIASES = {"tv": ["tv", "tv_monitor"], "chest of drawers": ["chest_of_drawers"],   # task word -> dataset category
           "sofa": ["sofa", "couch"]}                                               # HM3D says "couch" (Part 2)


class GroundTruth:
    def __init__(self, label_file, task, ids=None):
        """`ids`: accept exactly these dataset objects (abstract tasks, Part 2 Step 2: the answers are fixed by
        object id in data/tasks/<scene>_abstract.json, possibly of several categories)."""
        if ids is not None:
            objs = [o for o in json.load(open(label_file.replace(".json", "_objects.json"))) if o["id"] in set(ids)]
            assert len(objs) == len(set(ids)), f"answer ids missing from the label file: {sorted(ids)}"
            self.pts = np.asarray([o["center"] for o in objs], dtype=float)
            self.half = np.asarray([[o["size"][0] / 2, o["size"][2] / 2] for o in objs], dtype=float)
            self.ids = [int(o["id"]) for o in objs]
            self.categories = [o["category"] for o in objs]
            return
        labels = json.load(open(label_file))
        keys = ALIASES.get(task, [task])
        key = next((k for k in keys if k in labels), None)
        if key is None:
            raise KeyError(f"no ground-truth label for '{task}' in {label_file} (have: {sorted(labels)})")
        self.pts = np.asarray(labels[key], dtype=float)           # (N, 3) instances / points on the object
        # Footprints. Hand labels: each point is its own (zero-size) footprint; several points per object sample its
        # extent. Dataset labels: the bounding box (Habitat size order x, y-up, z -> ATLAS x, y, z = sx, sz, sy).
        self.half = np.zeros((len(self.pts), 2))
        self.ids = []                                              # dataset object ids (for exact visibility)
        objects = label_file.replace(".json", "_objects.json")
        if os.path.exists(objects):
            boxes = [o for o in json.load(open(objects)) if o["category"] == key]
            self.pts = np.asarray([o["center"] for o in boxes], dtype=float)
            self.half = np.asarray([[o["size"][0] / 2, o["size"][2] / 2] for o in boxes], dtype=float)
            self.ids = [int(o["id"]) for o in boxes if "id" in o]
        self.categories = [key] * len(self.pts)

    def nearest(self, pos_xy):
        """(category, id, distance) of the accepted object nearest a position: which answer the robot reached."""
        gap = np.maximum(np.abs(self.pts[:, :2] - np.asarray(pos_xy)[None]) - self.half, 0)
        i = int(np.argmin(np.linalg.norm(gap, axis=1)))
        return self.categories[i], (self.ids[i] if self.ids else None), round(float(np.linalg.norm(gap[i])), 2)

    def dist_xy(self, pos_xy):
        """Distance on the floor plane from a position to the nearest object footprint (0 inside it)."""
        gap = np.maximum(np.abs(self.pts[:, :2] - np.asarray(pos_xy)[None]) - self.half, 0)
        return float(np.min(np.linalg.norm(gap, axis=1)))

    def project(self, c2w, depth, intrinsics, occlusion_tol=0.10, sem=None, min_px=30):
        """Pixels (u, v) of labelled points that are in view and not hidden behind something.
        With a semantic frame and dataset ids (HM3D, Part 2): exact. A target counts as in view when >= `min_px` of its
        own pixels are on screen; its pixel is the one of them nearest their median. The depth test below checks a
        single centre point, which for a box measured from geometry sits inside the object, so a sofa's own front
        hid it (Part 2 Step 1, A62).
        The rendered surface at that pixel must not be more than `occlusion_tol` in front of the point: a wall-mounted
        TV seen from the other side of its wall is only ~0.1-0.2 m behind the wall surface, so 0.35 m (first version)
        counted it as visible (docs/engineering_log.md, A42)."""
        if sem is not None and self.ids:
            out = []
            for oid in self.ids:
                v, u = np.nonzero(sem == oid)
                if len(u) >= min_px:
                    k = np.argmin((u - np.median(u)) ** 2 + (v - np.median(v)) ** 2)
                    out.append((int(u[k]), int(v[k])))
            return out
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
        """Shortest walk from the start until within SUCCESS_RADIUS of an object (for SPL / path ratio).
        Geodesic to the walkable point nearest the object, minus the success radius (lower bound, >= 0). First version
        used the full geodesic, so an agent stopping 1.5 m away could 'beat' it (path ratio 3.04; A46)."""
        best = np.inf
        for p in self.pts:
            goal = env.snap_goal(p[:2])
            if goal is not None:
                best = min(best, env.geodesic(start_hab, goal))
        return float(max(best - SUCCESS_RADIUS, 0.0)) if np.isfinite(best) else best


def clip_at(rel, uv, radius=6):
    """Max relevancy in a small window around a pixel."""
    u, v = uv
    h, w = rel.shape
    return float(rel[max(0, v - radius):min(h, v + radius + 1), max(0, u - radius):min(w, u + radius + 1)].max())


def clip_top1_hit(rel, uvs, radius_px=30):
    """Does the single most relevant pixel lie on (near) a visible labelled target?"""
    v, u = np.unravel_index(np.argmax(rel), rel.shape)
    return any(abs(u - tu) <= radius_px and abs(v - tv) <= radius_px for tu, tv in uvs)
