"""Round 6 fix (A50): the MP3D object boxes written by inspect_semantics.py had size == 2 x centre for every object,
i.e. not real sizes (a 9.7 m bed, a 3.9 m toilet), so 'distance to the object footprint' was far too generous.

This script measures each object's real extent two independent ways and rewrites data/targets/<name>_objects.json:
  1. Habitat's semantic object boxes (prints the raw aabb / obb fields so we can see what went wrong)
  2. from the geometry (check): render the semantic + depth cameras from many navigable points, back-project the pixels of
     each object id into the world, and take the 2nd-98th percentile extent (robust to a few stray pixels)
Scoring uses the oriented boxes from the MP3D house file (obb: centre + world extent); the geometry measurement
checks them (centres agree to ~0.15 m; measured sizes are inflated by stray pixels for some objects).

  python scripts/fix_boxes.py --glb <17DRP5sb8fy.glb> --config <mp3d.scene_dataset_config.json> --name 17DRP5sb8fy
"""
import argparse
import collections
import json
import os
import sys

import habitat_sim
import numpy as np
import quaternion  # noqa: F401  (numpy-quaternion, ships with habitat-sim)
from habitat_sim.utils.common import quat_from_angle_axis

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.frames import habitat_to_atlas  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--glb", required=True)
p.add_argument("--config", required=True)
p.add_argument("--name", required=True)
p.add_argument("--views", type=int, default=600)
args = p.parse_args()

cfg = habitat_sim.SimulatorConfiguration()
cfg.scene_id, cfg.scene_dataset_config_file, cfg.gpu_device_id = args.glb, args.config, -1
specs = []
for uuid, kind in [("semantic", habitat_sim.SensorType.SEMANTIC), ("depth", habitat_sim.SensorType.DEPTH)]:
    s = habitat_sim.CameraSensorSpec()
    s.uuid, s.sensor_type, s.resolution, s.position = uuid, kind, [240, 320], [0.0, 1.25, 0.0]
    specs.append(s)
sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [habitat_sim.agent.AgentConfiguration(sensor_specifications=specs)]))
scene = sim.semantic_scene

# --- 1. what Habitat reports ------------------------------------------------------------------------------------
def fields(x):
    out = {}
    for n in ["min", "max", "center", "size", "sizes", "half_extents", "rotation"]:
        v = getattr(x, n, None)
        if v is None:
            continue
        try:
            v = v() if callable(v) else v
            out[n] = np.round(np.array(list(v), float), 3).tolist()
        except Exception as e:   # noqa: BLE001
            out[n] = f"<{type(v).__name__}: {e}>"
    return out

shown = 0
for o in scene.objects:
    if o is not None and o.category is not None and o.category.name() in ("tv_monitor", "toilet", "bed") and shown < 4:
        print(o.id, o.category.name(), "aabb", fields(o.aabb), "| obb", fields(getattr(o, "obb", None)) if getattr(o, "obb", None) is not None else "-")
        shown += 1

# --- 2. measure from rendered geometry -------------------------------------------------------------------------
fx = 320 / (2 * np.tan(np.radians(90) / 2))
pts = collections.defaultdict(list)
rng = np.random.default_rng(0)
for i in range(args.views):
    st = habitat_sim.AgentState()
    st.position = sim.pathfinder.get_random_navigable_point()
    st.rotation = quat_from_angle_axis(rng.uniform(0, 2 * np.pi), np.array([0.0, 1.0, 0.0]))
    sim.get_agent(0).set_state(st)
    o = sim.get_sensor_observations()
    sem, dep = o["semantic"].astype(np.int64), o["depth"]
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
        if 0 < oid < len(scene.objects):
            pts[oid].append(world[ids == oid])

def obb_box(ob):
    """Centre and world-axis extent of the object's oriented box (MP3D house file), Habitat coords.
    obb.to_aabb() returns the same broken origin-to-corner box as ob.aabb, so the 8 corners of the oriented box are
    transformed with Habitat's own local->world matrix instead (no guessing of the quaternion component order)."""
    import magnum as mn
    obb = ob.obb
    val = lambda x: x() if callable(x) else x
    c = np.array(list(val(obb.center)), float)
    h = np.array(list(val(obb.half_extents)), float)
    m = val(obb.local_to_world)
    corners = [np.array(list(m.transform_point(mn.Vector3(*(np.array(s3) * h))))) for s3 in
               [(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]]
    corners = np.array(corners)
    if np.linalg.norm(corners.mean(0) - c) > 0.05:   # local frame is unit-box based: corners are +-1, not +-h
        corners = np.array([np.array(list(m.transform_point(mn.Vector3(*s3)))) for s3 in
                            [(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]])
    return corners.mean(0), corners.max(0) - corners.min(0)


objs, disagree = [], []
for oid in range(len(scene.objects)):
    ob = scene.objects[oid]
    if ob is None or ob.category is None or getattr(ob, "obb", None) is None:
        continue
    c_hab, obb_sz = obb_box(ob)
    # Final box: anchored at the oriented-box centre (house file), sized from the rendered geometry using only this
    # object's pixels within 1.5 m of that centre (5th-95th percentile), so stray mislabelled pixels cannot inflate it.
    # (Both raw sources fail on size: the axis-aligned boxes run from the world origin to a corner, and the oriented
    # boxes' extents are erratic, e.g. an 11 m sofa and a 9 cm sink.)
    o = {"id": int(oid), "category": ob.category.name(), "obb_center": [round(float(x), 3) for x in habitat_to_atlas(c_hab)],
         "obb_size": [round(float(x), 3) for x in obb_sz]}
    P = np.concatenate(pts[oid]) if oid in pts else np.zeros((0, 3))
    near = P[np.linalg.norm((P - c_hab)[:, [0, 2]], axis=1) <= 1.5] if len(P) else P
    if len(near) >= 30:
        lo, hi = np.percentile(near, 5, axis=0), np.percentile(near, 95, axis=0)
        c_box, sz = (lo + hi) / 2, hi - lo
        o["source"], o["points"] = "geometry near house-file centre", int(len(near))
    else:                                   # never (or barely) seen from walkable points: centre only
        c_box, sz = c_hab, np.array([0.5, 0.5, 0.5])
        o["source"], o["points"] = "house-file centre, default 0.5 m size", int(len(near))
    o["center"] = [round(float(x), 3) for x in habitat_to_atlas(c_box)]
    o["size"] = [round(float(x), 3) for x in sz]                 # Habitat order (x, y-up, z), as before
    gap = float(np.linalg.norm((c_box - c_hab)[[0, 2]]))
    o["center_check_m"] = round(gap, 2)
    if gap > 0.5:
        disagree.append((o["category"], oid, round(gap, 2)))
    objs.append(o)
print(f"final box centre vs house-file centre: {len(disagree)} of {len(objs)} differ by > 0.5 m:",
      disagree[:20])
for c in ["tv_monitor", "sofa", "bed", "toilet", "sink", "chair"]:
    for o in [o for o in objs if o["category"] == c]:
        print(f"{c:11s} id {o['id']:3d}  centre {o['center']}  size {o['size']}  ({o['points']} px, {o['source']}; "
              f"house-file centre {o['obb_center']}, shift {o['center_check_m']} m)")
old = {o["id"]: o for o in json.load(open(f"data/targets/{args.name}_objects.backup.json"))}
moved = [np.linalg.norm(np.array(o["center"][:2]) - np.array(old[o["id"]]["center"][:2])) for o in objs if o["id"] in old]
print(f"{len(objs)} objects measured (of {len(old)} listed); centre shift vs old file: median {np.median(moved):.2f} m, "
      f"90th pct {np.percentile(moved, 90):.2f} m")
json.dump(objs, open(f"data/targets/{args.name}_objects.json", "w"), indent=1)
targets = collections.defaultdict(list)
for o in objs:
    targets[o["category"]].append(o["center"])
json.dump(targets, open(f"data/targets/{args.name}.json", "w"), indent=1)
print("rewrote", f"data/targets/{args.name}_objects.json")
sim.close()
