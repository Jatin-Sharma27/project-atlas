"""Round 7: ground truth for a ReplicaCAD apartment layout, taken from the scene itself (A55).

ReplicaCAD's furniture are separate objects with descriptive names (frl_apartment_sofa, ..._tv_screen, ...) placed at
exact poses, so unlike the MP3D scan labels (A50, A54) nothing has to be estimated. For every object this writes its
category, centre and world box, in the same format as the MP3D labels:
  data/targets/<scene>.json           category -> [centre (ATLAS x, y, z)]
  data/targets/<scene>_objects.json   [{id, handle, category, center, size (Habitat order x, y-up, z)}]
and, to check the labels by eye, outputs/round7/labels/<scene>_*.jpg: for each target instance the agent's camera
placed ~2 m away facing it with the box drawn in, plus a top-down map of the walkable area, boxes and the starts the
evaluation will use.

  python scripts/label_replicacad.py --scene apt_0 --targets tv sofa chair plant refrigerator table
"""
import argparse
import json
import math
import os
import sys

import cv2
import magnum as mn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.frames import habitat_to_atlas  # noqa: E402
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402

# object-name fragment -> category (first match wins)
CATS = [("tv_screen", "tv"), ("tv_object", "media box"), ("tvstand", "tv stand"), ("sofa", "sofa"), ("chair", "chair"),
        ("indoor_plant", "plant"), ("refrigerator", "refrigerator"), ("fridge", "refrigerator"),
        ("kitchen_counter", "kitchen counter"), ("table", "table"), ("beanbag", "beanbag"), ("bike", "bike"),
        ("lamp", "lamp"), ("cabinet", "cabinet"), ("drawer", "chest of drawers"), ("rug", "rug"), ("mat", "rug"),
        ("stool", "stool"), ("monitor_stand", "misc"), ("monitor", "monitor"), ("picture", "picture"),
        ("cushion", "cushion"), ("door", "door"), ("bin", "bin")]

p = argparse.ArgumentParser()
p.add_argument("--scene", default="apt_0")
p.add_argument("--targets", nargs="+", default=["tv", "sofa", "chair", "plant", "refrigerator", "table"])
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--start-offset", type=int, default=10)
args = p.parse_args()
OUT = "outputs/round7/labels"
os.makedirs(OUT, exist_ok=True)

config = os.path.join(os.environ["ATLAS_DATA"], "replica_cad", "replicaCAD.scene_dataset_config.json")
env = HabitatEnv(args.scene, seed=0, dataset_config=config, navmesh="static_objects", width=640, height=480)
sim = env.sim
print("physics (bullet):", getattr(sim.config.sim_cfg, "enable_physics", None), "| navmesh area",
      round(sim.pathfinder.navigable_area, 1), "m2")


def category(handle):
    h = handle.lower()
    return next((c for frag, c in CATS if frag in h), "misc")


def world_box(nodes):
    pts = []
    for node in nodes:
        bb = node.cumulative_bb
        T = node.absolute_transformation()
        for c in [(x, y, z) for x in (bb.min.x, bb.max.x) for y in (bb.min.y, bb.max.y) for z in (bb.min.z, bb.max.z)]:
            pts.append(np.array(T.transform_point(mn.Vector3(*c))))
    pts = np.array(pts)
    return pts.min(0), pts.max(0)


objects = []
rom = sim.get_rigid_object_manager()
for h in rom.get_object_handles():
    o = rom.get_object_by_handle(h)
    objects.append((h, [o.root_scene_node]))
aom = sim.get_articulated_object_manager()
for h in aom.get_object_handles():
    ao = aom.get_object_by_handle(h)
    nodes = [ao.root_scene_node] + [ao.get_link_scene_node(i) for i in ao.get_link_ids()]
    objects.append((h, nodes))
print(f"{len(rom.get_object_handles())} rigid objects, {len(aom.get_object_handles())} articulated objects")

out, labels = [], {}
for i, (h, nodes) in enumerate(objects):
    lo, hi = world_box(nodes)
    c_hab = (lo + hi) / 2
    cat = category(h)
    centre = habitat_to_atlas(c_hab).round(3).tolist()
    out.append({"id": i, "handle": h, "category": cat, "center": centre, "size": (hi - lo).round(3).tolist(),
                "source": "ReplicaCAD scene instance (exact)"})
    labels.setdefault(cat, []).append(centre)
for o in out:
    if o["category"] != "misc":
        print(f"  {o['category']:16s} {o['handle'][:45]:45s} centre {o['center']} size {o['size']}")
missing = [t for t in args.targets if t not in labels]
print("targets:", {t: len(labels.get(t, [])) for t in args.targets}, "MISSING:" if missing else "", missing or "")
json.dump(labels, open(f"data/targets/{args.scene}.json", "w"), indent=1)
json.dump(out, open(f"data/targets/{args.scene}_objects.json", "w"), indent=1)

# --- check by eye: the camera ~2 m from each target instance, box drawn in ------------------------------------
fx, fy, cx, cy = env.intrinsics
for t in args.targets:
    for k, o in enumerate([o for o in out if o["category"] == t]):
        c = np.array(o["center"])
        best = None
        for _ in range(400):
            q = np.asarray(sim.pathfinder.get_random_navigable_point())
            qa = habitat_to_atlas(q)
            d = math.hypot(qa[0] - c[0], qa[1] - c[1])
            if 1.5 < d < 3.0 and abs(q[1] - env.position[1]) < 0.5 and (best is None or abs(d - 2.2) < best[0]):
                best = (abs(d - 2.2), q, qa)
        if best is None:
            print(f"  no viewpoint for {t} #{k}")
            continue
        _, q, qa = best
        yaw = math.degrees(math.atan2(c[1] - qa[1], c[0] - qa[0])) - 90   # ATLAS +y = Habitat -z = yaw 0
        rgb, depth, c2w = env.reset(q, yaw_deg=yaw)
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        sx, sy_up, sz = o["size"]
        half = np.array([sx, sz, sy_up]) / 2            # ATLAS axes: x, y (= -Habitat z), z up
        corners = [c + half * np.array([a, b, e]) for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)]
        w2c = np.linalg.inv(c2w)
        uv = []
        for p3 in corners:
            x, y, z = (w2c @ np.append(p3, 1))[:3]
            if z > 0.1:
                uv.append((fx * x / z + cx, fy * y / z + cy))
        if len(uv) >= 2:
            uv = np.array(uv)
            cv2.rectangle(img, tuple(uv.min(0).clip(0, 4000).astype(int)), tuple(uv.max(0).clip(0, 4000).astype(int)),
                          (255, 0, 255), 2)
        cv2.putText(img, f"{args.scene} {t} #{k} size {np.round(o['size'], 2).tolist()}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        cv2.imwrite(os.path.join(OUT, f"{args.scene}_{t.replace(' ', '_')}_{k}.jpg"), img)

# --- top-down map: walkable area, boxes, the evaluation's start positions -------------------------------------
pts = np.array([habitat_to_atlas(sim.pathfinder.get_random_navigable_point()) for _ in range(20000)])
lo, hi = pts[:, :2].min(0) - 1, pts[:, :2].max(0) + 1
S = 60
H, W = int((hi[1] - lo[1]) * S), int((hi[0] - lo[0]) * S)
m = np.full((H, W, 3), 30, np.uint8)
px = lambda xy: (int((xy[0] - lo[0]) * S), int((hi[1] - xy[1]) * S))
for q in pts:
    cv2.circle(m, px(q), 2, (90, 90, 90), -1)
colours = [(214, 120, 42), (52, 104, 235), (122, 175, 27), (0, 161, 237), (164, 123, 232), (133, 137, 138)]
for t, col in zip(args.targets, colours):
    for o in [o for o in out if o["category"] == t]:
        c, s = np.array(o["center"]), np.array(o["size"])
        cv2.rectangle(m, px(c[:2] - [s[0] / 2, -s[2] / 2]), px(c[:2] + [s[0] / 2, -s[2] / 2]), col, 2)
        cv2.putText(m, t, px(c[:2] + [s[0] / 2, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
starts = {}
for seed in args.seeds:
    env.rng = np.random.default_rng(seed)
    sim.pathfinder.seed(seed + args.start_offset)
    env.reset_good()
    a = habitat_to_atlas(env.position)
    starts[seed] = a.round(2).tolist()
    cv2.circle(m, px(a), 6, (255, 255, 255), -1)
    cv2.putText(m, f"s{seed}", px(a + [0.15, 0.15, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
cv2.imwrite(os.path.join(OUT, f"{args.scene}_map.png"), m)
print("starts (ATLAS):", starts)
env.close()
