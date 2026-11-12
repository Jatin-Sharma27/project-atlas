"""Visual check of the corrected MP3D ground truth (A50): for each target category, stand 1.5-3 m from each labelled
instance, look at its box centre, and draw the centre (cross) and the box's projected corners on the RGB image.
Writes outputs/round6/box_check.jpg (one tile per instance, label underneath).

  python scripts/check_boxes.py --glb <17DRP5sb8fy.glb> --config <mp3d.scene_dataset_config.json> --name 17DRP5sb8fy
"""
import argparse
import json
import os
import sys

import cv2
import habitat_sim
import imageio.v2 as imageio
import numpy as np
import quaternion  # noqa: F401
from habitat_sim.utils.common import quat_from_angle_axis

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.frames import atlas_to_habitat  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--glb", required=True)
p.add_argument("--config", required=True)
p.add_argument("--name", required=True)
p.add_argument("--cats", nargs="+", default=["tv_monitor", "sofa", "bed", "toilet", "sink", "chair"])
args = p.parse_args()

cfg = habitat_sim.SimulatorConfiguration()
cfg.scene_id, cfg.scene_dataset_config_file, cfg.gpu_device_id = args.glb, args.config, -1
s = habitat_sim.CameraSensorSpec()
s.uuid, s.sensor_type, s.resolution, s.position = "rgb", habitat_sim.SensorType.COLOR, [240, 320], [0.0, 1.25, 0.0]
sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [habitat_sim.agent.AgentConfiguration(sensor_specifications=[s])]))
fx = 320 / (2 * np.tan(np.radians(90) / 2))
objs = json.load(open(f"data/targets/{args.name}_objects.json"))
tiles = []
rng = np.random.default_rng(0)
for cat in args.cats:
    for o in [o for o in objs if o["category"] == cat][:5]:
        c = np.array(atlas_to_habitat(o["center"]), float)
        best = None
        for _ in range(600):
            q = np.array(sim.pathfinder.get_random_navigable_point())
            d = np.linalg.norm((c - q)[[0, 2]])
            if abs(q[1] - (c[1] - 1.0)) < 1.2 and 1.5 < d < 3.0:
                hit = sim.pathfinder.try_step(q, q)   # keep it simple: any walkable point at that distance
                if best is None or abs(d - 2.2) < abs(best[1] - 2.2):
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
            pc = R.T @ (pw - t)                 # OpenGL camera: x right, y up, -z forward
            if pc[2] >= -0.05:
                return None
            return int(160 + fx * pc[0] / -pc[2]), int(120 - fx * pc[1] / -pc[2])
        sz = np.array(o["size"], float) / 2
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz_ in (-1, 1):
                    uv = proj(c + np.array([sx, sy, sz_]) * sz)
                    if uv:
                        cv2.circle(img, uv, 3, (255, 255, 0), -1)
        uv = proj(c)
        if uv:
            cv2.drawMarker(img, uv, (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
        cv2.putText(img, f"{cat} #{o['id']} ({best[1]:.1f} m)", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, f"{cat} #{o['id']} ({best[1]:.1f} m)", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(img)
cols = 4
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
os.makedirs("outputs/round6", exist_ok=True)
imageio.imwrite("outputs/round6/box_check.jpg", grid)
print("wrote outputs/round6/box_check.jpg with", len(tiles), "tiles")
sim.close()
