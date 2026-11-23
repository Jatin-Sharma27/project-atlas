"""Part 2, Step 0: ground truth for one HM3D v0.2 scene, and a visual check of it (CPU only).

HM3D-Semantics labels every object in the scan with a free-text category ("chair", "sofa", "tv", "potted plant"...).
Habitat exposes each object's axis-aligned box. Round 6 taught us not to trust dataset boxes blindly (A50: MP3D boxes
ran from the world origin to a corner), so every box is measured a second way, from the rendered geometry: render the
semantic + depth cameras from many walkable points (every floor), back-project each object's pixels, and take the
5th-95th percentile extent. We keep the geometry box when it has enough pixels and report how far the two disagree.

Outputs (scene = e.g. 00824-Dd4bFSTQ8gi):
  data/targets/<scene>_objects.json   every object: id, category, centre (ATLAS xyz), size (Habitat x, y-up, z), checks
  data/targets/<scene>.json           category -> list of centres (format read by atlas_sim.metrics.GroundTruth)
  outputs/part2/step0/<scene>_categories.csv   category, count (what can be asked for in this house)
  outputs/part2/step0/<scene>_boxcheck.jpg     RGB views of target instances, box corners + centre drawn
  outputs/part2/step0/<scene>_semantic.jpg     RGB | semantic ids | depth for a few views (does the labelling line up?)
  outputs/part2/step0/<scene>_summary.json     counts, floors, box agreement

  python scripts/label_hm3d.py --split val --scene 00824-Dd4bFSTQ8gi
"""
import argparse
import collections
import csv
import glob
import json
import os
import sys

import cv2
import habitat_sim
import imageio.v2 as imageio
import numpy as np
import quaternion  # noqa: F401  (numpy-quaternion, ships with habitat-sim)
from habitat_sim.utils.common import quat_from_angle_axis

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.frames import habitat_to_atlas  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--split", default="val")
p.add_argument("--scene", default="00824-Dd4bFSTQ8gi")
p.add_argument("--views", type=int, default=800)
p.add_argument("--check", nargs="+", default=["chair", "sofa", "couch", "bed", "toilet", "tv", "plant", "table", "sink"],
               help="categories (substring match) drawn in the box-check image")
args = p.parse_args()

root = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "hm3d", args.split)
glb = glob.glob(os.path.join(root, "**", args.scene, "*.basis.glb"), recursive=True)
config = glob.glob(os.path.join(root, "**", "*.scene_dataset_config.json"), recursive=True)
assert glb, f"no {args.scene}/*.basis.glb under {root}"
assert config, f"no scene_dataset_config.json under {root}"
print("scene", glb[0], "\nconfig", config[0], flush=True)
out_dir = os.path.join("outputs", "part2", "step0")
os.makedirs(out_dir, exist_ok=True)

cfg = habitat_sim.SimulatorConfiguration()
cfg.scene_id, cfg.scene_dataset_config_file, cfg.gpu_device_id = glb[0], config[0], -1
specs = []
for uuid, kind in [("rgb", habitat_sim.SensorType.COLOR), ("semantic", habitat_sim.SensorType.SEMANTIC),
                   ("depth", habitat_sim.SensorType.DEPTH)]:
    s = habitat_sim.CameraSensorSpec()
    s.uuid, s.sensor_type, s.resolution, s.position = uuid, kind, [240, 320], [0.0, 1.25, 0.0]
    specs.append(s)
sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [habitat_sim.agent.AgentConfiguration(sensor_specifications=specs)]))
assert sim.pathfinder.is_loaded, "no navmesh"
scene = sim.semantic_scene
print(f"{len(scene.objects)} semantic objects, {len(scene.regions)} regions, {len(scene.levels)} levels", flush=True)

# --- 1. what Habitat reports ------------------------------------------------------------------------------------
listed = {}
for ob in scene.objects:
    if ob is None or ob.category is None:
        continue
    # the id the semantic camera writes per pixel (HM3D object ids are strings like "<region>_<n>")
    oid = int(getattr(ob, "semantic_id", -1))
    if oid < 0:
        oid = int(str(ob.id).split("_")[-1])
    bb = ob.aabb  # Magnum Range3D in habitat-sim 0.3.3: center()/size() are methods (attributes in older builds)
    c = np.array(bb.center() if callable(bb.center) else bb.center, float)
    sz = np.array(bb.size() if callable(getattr(bb, "size", None)) else bb.sizes, float)
    listed[oid] = {"category": ob.category.name().strip().lower(), "aabb_center": c, "aabb_size": sz}
print(f"{len(listed)} objects with a category", flush=True)

# --- 2. measure from rendered geometry (every floor) -----------------------------------------------------------
fx = 320 / (2 * np.tan(np.radians(90) / 2))
pts = collections.defaultdict(list)
rng = np.random.default_rng(0)
heights = []
sample_views = []
for i in range(args.views):
    st = habitat_sim.AgentState()
    st.position = sim.pathfinder.get_random_navigable_point()
    heights.append(float(st.position[1]))
    st.rotation = quat_from_angle_axis(rng.uniform(0, 2 * np.pi), np.array([0.0, 1.0, 0.0]))
    sim.get_agent(0).set_state(st)
    o = sim.get_sensor_observations()
    sem, dep = o["semantic"].astype(np.int64), o["depth"]
    if i < 6:
        sample_views.append((o["rgb"][..., :3].copy(), sem.copy(), dep.copy()))
    ss = sim.get_agent(0).get_state().sensor_states["depth"]
    R = quaternion.as_rotation_matrix(ss.rotation)
    v, u = np.mgrid[0:240:2, 0:320:2]
    v, u = v.ravel(), u.ravel()
    z = dep[v, u]
    ok = (z > 0.1) & (z < 6.0)
    v, u, z = v[ok], u[ok], z[ok]
    cam = np.stack([(u - 160) / fx * z, -(v - 120) / fx * z, -z])
    world = (R @ cam).T + np.array(ss.position)
    ids = sem[v, u]
    for oid in np.unique(ids):
        if oid in listed:
            pts[int(oid)].append(world[ids == oid])
    if i % 200 == 0:
        print(f"  view {i}/{args.views}", flush=True)

# floors: cluster the walkable heights (a new floor every > 1.5 m)
hs = np.sort(np.round(heights, 1))
floors = [hs[0]] + [b for a, b in zip(hs[:-1], hs[1:]) if b - a > 1.5]

objs, disagree = [], []
for oid, L in sorted(listed.items()):
    c_hab, sz_hab = L["aabb_center"], L["aabb_size"]
    aabb_sane = bool(np.all(sz_hab > 0) and np.all(sz_hab < 8.0))
    P = np.concatenate(pts[oid]) if oid in pts else np.zeros((0, 3))
    near = P[np.linalg.norm((P - c_hab)[:, [0, 2]], axis=1) <= max(1.5, float(np.max(sz_hab[[0, 2]])))] if (len(P) and aabb_sane) else P
    o = {"id": oid, "category": L["category"], "aabb_center": [round(float(x), 3) for x in habitat_to_atlas(c_hab)],
         "aabb_size": [round(float(x), 3) for x in sz_hab], "aabb_sane": aabb_sane, "points": int(len(near))}
    if len(near) >= 30:
        lo, hi = np.percentile(near, 5, axis=0), np.percentile(near, 95, axis=0)
        c_box, sz = (lo + hi) / 2, hi - lo
        o["source"] = "geometry"
    elif aabb_sane:
        c_box, sz = c_hab, sz_hab
        o["source"] = "habitat aabb (too few pixels seen)"
    else:
        continue
    o["center"] = [round(float(x), 3) for x in habitat_to_atlas(c_box)]
    o["size"] = [round(float(x), 3) for x in sz]
    gap = float(np.linalg.norm((c_box - c_hab)[[0, 2]]))
    o["center_check_m"] = round(gap, 2)
    if aabb_sane and gap > 0.5:
        disagree.append((o["category"], oid, round(gap, 2)))
    objs.append(o)

json.dump(objs, open(f"data/targets/{args.scene}_objects.json", "w"), indent=1)
targets = collections.defaultdict(list)
for o in objs:
    targets[o["category"]].append(o["center"])
json.dump(targets, open(f"data/targets/{args.scene}.json", "w"), indent=1)
counts = collections.Counter(o["category"] for o in objs)
with open(os.path.join(out_dir, f"{args.scene}_categories.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["category", "count"])
    w.writerows(counts.most_common())
summary = {"scene": args.scene, "objects_listed": len(listed), "objects_kept": len(objs),
           "from_geometry": sum(o["source"] == "geometry" for o in objs), "categories": len(counts),
           "floors_walkable_heights_m": [round(float(x), 1) for x in floors],
           "aabb_insane": sum(not L for L in [o["aabb_sane"] for o in objs]),
           "centre_disagree_gt_0.5m": len(disagree), "disagree_examples": disagree[:15],
           "navigable_area_m2": round(float(sim.pathfinder.navigable_area), 1),
           "top_categories": counts.most_common(40)}
json.dump(summary, open(os.path.join(out_dir, f"{args.scene}_summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "top_categories"}, indent=1))
print("top categories:", counts.most_common(40), flush=True)

# --- 3. pictures: semantic alignment + box check ----------------------------------------------------------------
pal = np.random.default_rng(1).integers(40, 255, (max(listed) + 2, 3), dtype=np.uint8)
rows = []
for rgb, sem, dep in sample_views[:4]:
    semc = pal[np.clip(sem, 0, len(pal) - 1)]
    d = (np.clip(dep / 6.0, 0, 1) * 255).astype(np.uint8)
    rows.append(np.hstack([rgb, semc, np.dstack([d] * 3)]))
imageio.imwrite(os.path.join(out_dir, f"{args.scene}_semantic.jpg"), np.vstack(rows))

tiles = []
for want in args.check:
    for o in [o for o in objs if want in o["category"]][:3]:
        c = np.array([o["center"][0], o["center"][2], -o["center"][1]])      # ATLAS -> Habitat
        best = None
        for _ in range(800):
            q = np.array(sim.pathfinder.get_random_navigable_point())
            d = np.linalg.norm((c - q)[[0, 2]])
            if abs(q[1] - (c[1] - 0.8)) < 1.2 and 1.5 < d < 3.5 and (best is None or abs(d - 2.3) < abs(best[1] - 2.3)):
                best = (q, d)
        if best is None:
            continue
        pos = best[0]
        yaw = np.arctan2(-(c[0] - pos[0]), -(c[2] - pos[2]))
        st = habitat_sim.AgentState()
        st.position, st.rotation = pos, quat_from_angle_axis(yaw, np.array([0.0, 1.0, 0.0]))
        sim.get_agent(0).set_state(st)
        img = np.ascontiguousarray(sim.get_sensor_observations()["rgb"][..., :3])
        ss = sim.get_agent(0).get_state().sensor_states["rgb"]
        R, t = quaternion.as_rotation_matrix(ss.rotation), np.array(ss.position)

        def proj(pw):
            pc = R.T @ (pw - t)
            if pc[2] >= -0.05:
                return None
            return int(160 + fx * pc[0] / -pc[2]), int(120 - fx * pc[1] / -pc[2])
        half = np.array(o["size"], float) / 2
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz_ in (-1, 1):
                    uv = proj(c + np.array([sx, sy, sz_]) * half)
                    if uv:
                        cv2.circle(img, uv, 3, (255, 255, 0), -1)
        uv = proj(c)
        if uv:
            cv2.drawMarker(img, uv, (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
        label = f"{o['category'][:18]} #{o['id']} ({best[1]:.1f} m)"
        cv2.putText(img, label, (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, label, (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(img)
if tiles:
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    imageio.imwrite(os.path.join(out_dir, f"{args.scene}_boxcheck.jpg"), grid)
print("wrote", out_dir, "and data/targets/" + args.scene + "*.json")
sim.close()
