"""List the labelled objects of a semantic scene (MP3D example) and check the semantic camera renders.
Writes data/targets/<scene>_objects.json (every object: id, category, centre, size in ATLAS coords) and
data/targets/<scene>.json (category -> list of object centres, for GroundTruth), plus a test semantic frame.
Usage: python scripts/inspect_semantics.py --glb <path to .glb> --name 17DRP5sb8fy
"""
import argparse
import collections
import json
import os
import sys

import habitat_sim
import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.frames import habitat_to_atlas  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--glb", required=True)
p.add_argument("--name", required=True)
p.add_argument("--config", default=None, help="scene dataset config (mp3d.scene_dataset_config.json)")
args = p.parse_args()

cfg = habitat_sim.SimulatorConfiguration()
cfg.scene_id = args.glb
if args.config:
    cfg.scene_dataset_config_file = args.config
cfg.gpu_device_id = -1
specs = []
for uuid, kind in [("rgb", habitat_sim.SensorType.COLOR), ("semantic", habitat_sim.SensorType.SEMANTIC),
                   ("depth", habitat_sim.SensorType.DEPTH)]:
    s = habitat_sim.CameraSensorSpec()
    s.uuid, s.sensor_type, s.resolution, s.position = uuid, kind, [240, 320], [0.0, 1.25, 0.0]
    specs.append(s)
sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [habitat_sim.agent.AgentConfiguration(sensor_specifications=specs)]))
scene = sim.semantic_scene
objs = []
for o in scene.objects:
    if o is None or o.category is None:
        continue
    get = lambda a, *names: next(v() if callable(v) else v for v in (getattr(a, n, None) for n in names) if v is not None)
    c, sz = np.array(list(get(o.aabb, "center"))), np.array(list(get(o.aabb, "sizes", "size")))
    objs.append({"id": int(o.id.split("_")[-1]), "category": o.category.name(),
                 "center": [round(float(v), 3) for v in habitat_to_atlas(c)],
                 "size": [round(float(v), 3) for v in sz]})
counts = collections.Counter(o["category"] for o in objs)
print(f"{len(objs)} labelled objects, {len(counts)} categories, {len(scene.regions)} regions, {len(scene.levels)} levels")
print(counts.most_common(40))
os.makedirs("data/targets", exist_ok=True)
json.dump(objs, open(f"data/targets/{args.name}_objects.json", "w"), indent=1)
targets = collections.defaultdict(list)
for o in objs:
    targets[o["category"]].append(o["center"])
json.dump(targets, open(f"data/targets/{args.name}.json", "w"), indent=1)

# Alignment check: stand ~1.5-3 m from a labelled TV, look at its centre; the semantic id at the image centre should
# be that TV (or something right in front of it), and the RGB should show a TV.
from habitat_sim.utils.common import quat_from_angle_axis  # noqa: E402
tv = next(o for o in scene.objects if o is not None and o.category is not None and o.category.name() == "tv_monitor")
get = lambda a, *names: next(v() if callable(v) else v for v in (getattr(a, n, None) for n in names) if v is not None)
c = np.array(list(get(tv.aabb, "center")))
best = None
for _ in range(400):
    q = np.array(sim.pathfinder.get_random_navigable_point())
    d = np.linalg.norm((c - q)[[0, 2]])
    if 1.5 < d < 3.0 and (best is None or d < best[1]):
        best = (q, d)
pos = best[0]
yaw = np.arctan2(-(c[0] - pos[0]), -(c[2] - pos[2]))   # Habitat: forward is -z, yaw about +y
state = habitat_sim.AgentState()
state.position, state.rotation = pos, quat_from_angle_axis(yaw, np.array([0.0, 1.0, 0.0]))
sim.get_agent(0).set_state(state)
obs = sim.get_sensor_observations()
centre_id = int(obs["semantic"][120, 160])
print(f"TV object id {tv.id} at {c.round(2).tolist()}, viewed from {np.round(pos, 2).tolist()} ({best[1]:.1f} m); "
      f"semantic id at image centre: {centre_id} -> {scene.objects[centre_id].category.name() if centre_id < len(scene.objects) and scene.objects[centre_id] else '?'}")
sem = obs["semantic"].astype(np.int64)
ids = np.unique(sem)
print("semantic frame: ids", ids[:20], "...", len(ids), "distinct objects in view")
rng = np.random.default_rng(0)
palette = rng.integers(0, 255, (sem.max() + 1, 3), dtype=np.uint8)
os.makedirs("outputs/round5", exist_ok=True)
imageio.imwrite(f"outputs/round5/{args.name}_semantic_test.jpg", np.hstack([obs["rgb"][..., :3], palette[sem]]))

# 3D alignment check over several random views: back-project each visible object's pixels with depth and test whether
# they fall inside that object's labelled bounding box (+0.25 m). If labels and geometry agree, most should.
import quaternion  # noqa: E402,F401  (numpy-quaternion, ships with habitat-sim)
fx = 320 / (2 * np.tan(np.radians(90) / 2))
inside, total = 0, 0
for _ in range(15):
    state = habitat_sim.AgentState()
    state.position = sim.pathfinder.get_random_navigable_point()
    state.rotation = quat_from_angle_axis(np.random.uniform(0, 2 * np.pi), np.array([0.0, 1.0, 0.0]))
    sim.get_agent(0).set_state(state)
    o = sim.get_sensor_observations()
    sem, dep = o["semantic"].astype(np.int64), o["depth"]
    s_state = sim.get_agent(0).get_state().sensor_states["depth"]
    R = quaternion.as_rotation_matrix(s_state.rotation)
    for oid in np.unique(sem):
        if oid == 0 or oid >= len(scene.objects) or scene.objects[oid] is None:
            continue
        name = scene.objects[oid].category.name() if scene.objects[oid].category else ""
        if name in ("wall", "floor", "ceiling", "void", ""):
            continue
        v, u = np.nonzero((sem == oid) & (dep > 0))
        if len(u) < 50:
            continue
        z = dep[v, u]
        cam = np.stack([(u - 160) / fx * z, -(v - 120) / fx * z, -z])        # OpenGL camera: y up, -z forward
        world = (R @ cam).T + np.array(s_state.position)
        pt = np.median(world, axis=0)
        bb = scene.objects[oid].aabb
        cc, sz = np.array(list(get(bb, "center"))), np.array(list(get(bb, "sizes", "size")))
        total += 1
        inside += bool(np.all(np.abs(pt - cc) <= sz / 2 + 0.25))
print(f"3D alignment: {inside}/{total} visible objects have their pixels inside their labelled box")
sim.close()
