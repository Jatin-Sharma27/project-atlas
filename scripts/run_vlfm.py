"""VLFM (Yokoyama et al., ICRA 2024) on the official HM3D ObjectNav v2 episodes, in our own Habitat loop.

Why a loop of our own: VLFM is published for habitat-lab 0.2.4 + torch 1.12 (cu113), which cannot run on this
cluster's GPUs (CUDA 12 only). Its policy (HabitatITMPolicyV2: BLIP-2 value map, frontiers from its own obstacle map,
GroundingDINO / YOLOv7 / MobileSAM detection, a PointNav policy to reach goals) is driven here directly, with the
observations habitat-lab would give it. It never sees Habitat's navmesh: it maps obstacles from its own depth images.

Kept as VLFM publishes it (config/experiments/vlfm_objectnav_hm3d.yaml + habitat's objectnav_hm3d benchmark):
  RGB-D 640x480, HFOV 79, camera 0.88 m, depth 0.5-5.0 m (normalised), 0.25 m forward / 30 deg turns, 500 steps,
  VLFMConfig defaults (text prompt "Seems like there is a target_object ahead.", pointnav stop radius 0.9 m, ...).
Scored exactly like scripts/run_objectnav.py (the ATLAS runs on the same episodes): success = the policy calls STOP
and the geodesic distance to the nearest official goal view point is <= 0.1 m; SPL with the episode's geodesic.
Deviations, stated with every number: library versions (torch 2.7.1, habitat-sim 0.3.3, GroundingDINO's PyTorch
deformable attention instead of its CUDA op), Mesa CPU rendering, sensors built by our HabitatEnv wrapper.

  python scripts/run_vlfm.py --scene 00824-Dd4bFSTQ8gi --out outputs/vlfm/00824-Dd4bFSTQ8gi [--limit 2]
Needs the four VLFM model servers running (hpc/vlfm_eval.sbatch starts them).
"""
import argparse
import glob
import gzip
import json
import math
import os
import sys
import time
import traceback

import habitat_sim
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402

from habitat_baselines.common.tensor_dict import TensorDict  # noqa: E402
import atlas_sim.vlfm_compat  # noqa: E402,F401  (habitat-baselines 0.3 patches for VLFM, A88)

from vlfm.policy.habitat_policies import HM3D_ID_TO_NAME, HabitatITMPolicyV2  # noqa: E402
from vlfm.policy.base_objectnav_policy import VLFMConfig  # noqa: E402

CAM_H, HFOV, W, H, MIN_D, MAX_D, TURN = 0.88, 79.0, 640, 480, 0.5, 5.0, 30.0
ACTIONS = {1: "move_forward", 2: "turn_left", 3: "turn_right"}

p = argparse.ArgumentParser()
p.add_argument("--scene", required=True)
p.add_argument("--episodes", default="data/objectnav_hm3d_v2")
p.add_argument("--steps", type=int, default=500)
p.add_argument("--success-distance", type=float, default=0.1)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--pointnav", default=os.path.join(os.environ.get("VLFM_DIR", "."), "data", "pointnav_weights.pth"))
p.add_argument("--out", required=True)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

h = args.scene.split("-", 1)[1]
D = json.load(gzip.open(os.path.join(args.episodes, f"{h}.json.gz")))
episodes = D["episodes"]
# same selection as scripts/run_objectnav.py (N evenly spaced through the file), so VLFM runs the SAME episodes as ATLAS.
# Was D["episodes"][:limit] (first N) in jobs 18736-39: only 40 of 96 episodes matched ours (A94).
if args.limit and args.limit < len(episodes):
    episodes = [episodes[i] for i in np.unique(np.linspace(0, len(episodes) - 1, args.limit).round().astype(int))]
cat_id = D["category_to_task_category_id"]
SD = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "hm3d")
split = next(sp for sp in ("val", "minival") if os.path.isdir(os.path.join(SD, sp, args.scene)))
env = HabitatEnv(glob.glob(os.path.join(SD, split, args.scene, "*.basis.glb"))[0], width=W, height=H, hfov=HFOV,
                 sensor_height=CAM_H, turn_deg=TURN, seed=0,
                 dataset_config=glob.glob(os.path.join(SD, split, f"hm3d_annotated_{split}_basis.scene_dataset_config.json"))[0])

cfg = {k: getattr(VLFMConfig, k) for k in VLFMConfig.kwaarg_names}
cfg.update(pointnav_policy_path=args.pointnav, camera_height=CAM_H, min_depth=MIN_D, max_depth=MAX_D,
           camera_fov=HFOV, image_width=W, dataset_type="hm3d", visualize=False)
policy = HabitatITMPolicyV2(**cfg)


def yaw_of(rot):
    """Habitat quaternion (rotation about +y) -> yaw angle (rad)."""
    q = habitat_sim.utils.common.quat_to_coeffs(rot) if not isinstance(rot, (list, np.ndarray)) else np.asarray(rot)
    return 2 * math.atan2(q[1], q[3])                      # coeffs = [x, y, z, w]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def observations(depth_m, rgb, pos, yaw, p0, yaw0, goal_id):
    """What habitat-lab's ObjectNav task gives VLFM: normalised depth, EpisodicGPS, EpisodicCompass, Heading."""
    d = (np.clip(depth_m, MIN_D, MAX_D) - MIN_D) / (MAX_D - MIN_D)
    rel = np.asarray(pos) - np.asarray(p0)
    a = -yaw0                                              # rotate the offset into the start frame
    x, z = rel[0] * math.cos(a) + rel[2] * math.sin(a), -rel[0] * math.sin(a) + rel[2] * math.cos(a)
    # on the GPU, as habitat-baselines hands them to VLFM: VLFM's move_obs_to_device only moves numpy arrays, so CPU
    # tensors reached the PointNav network unmoved (job 19328: 'Input type (torch.FloatTensor) and weight type
    # (torch.cuda.FloatTensor)', A91)
    t = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v), dtype=dt, device=DEV).unsqueeze(0)  # noqa: E731
    return TensorDict({"rgb": t(rgb, torch.uint8), "depth": t(d[..., None]),
                       "gps": t([-z, x]), "compass": t([wrap(yaw - yaw0)]), "heading": t([wrap(yaw)]),
                       "objectgoal": t([goal_id], torch.long)})


def geodesic_to_viewpoints(pos, goals):
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_start = np.asarray(pos, dtype=np.float32)
    path.requested_ends = [np.asarray(v["agent_state"]["position"], dtype=np.float32)
                           for g in goals for v in g["view_points"]]
    return float(path.geodesic_distance) if env.sim.pathfinder.find_path(path) else float("inf")


rows = []
for ep in episodes:
    cat = ep["object_category"]
    goals = D["goals_by_category"][f"{h}.basis.glb_{cat}"]
    name = f"{args.scene}_ep{ep['episode_id']}_{cat}_vlfm"
    done = os.path.join(args.out, name + ".json")
    if os.path.exists(done):
        rows.append(json.load(open(done)))
        continue
    q = ep["start_rotation"]
    yaw0 = 2 * math.atan2(q[1], q[3])
    rgb, depth, _ = env.reset(ep["start_position"], yaw_deg=math.degrees(yaw0))
    p0 = np.asarray(ep["start_position"])
    goal_id = cat_id[cat]
    # no policy._reset() here: VLFM resets itself, and reads the target name, on the first step of an episode (masks = 0),
    # but only if it was not reset just before ('if not self._did_reset and masks[0] == 0'). Calling _reset() here left
    # the target as '' for the whole episode: GroundingDINO got empty captions, YOLOv7 was never asked (job 19329, A91).
    masks = torch.zeros(1, 1, dtype=torch.bool, device=DEV)
    pl, stopped, steps, collisions, t0, err = 0.0, False, 0, 0, time.time(), None
    print(f"== {name}: '{HM3D_ID_TO_NAME[goal_id]}', geodesic {ep['info']['geodesic_distance']:.2f} m", flush=True)
    try:
        while steps < args.steps:
            st = env.agent.get_state()
            obs = observations(depth, rgb, st.position, yaw_of(st.rotation), p0, yaw0, goal_id)
            out = policy.act(obs, None, None, masks, deterministic=True)
            masks = torch.ones(1, 1, dtype=torch.bool, device=DEV)
            a = int(out.actions[0].item())
            steps += 1
            if a == 0:
                stopped = True
                break
            before = env.position
            rgb, depth, _ = env.step(ACTIONS[a])
            pl += float(np.linalg.norm(env.position - before))
            collisions += int(env.last_collided)
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
    d_end = geodesic_to_viewpoints(env.position, goals)
    ok = bool(stopped and d_end <= args.success_distance)
    g0 = ep["info"]["geodesic_distance"]
    res = dict(scene=args.scene, episode=name, episode_id=ep["episode_id"], category=cat, variant="vlfm",
               steps=steps, path_length_m=round(pl, 3), collision_steps=collisions, seconds=round(time.time() - t0, 1),
               gpu_mem_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
               error=err,
               official={"success": ok, "stopped": stopped, "dist_to_goal_m": round(d_end, 3), "geodesic_start_m": g0,
                         "spl": round(ok * g0 / max(pl, g0), 4) if ok else 0.0,
                         "success_distance_m": args.success_distance, "max_steps": args.steps})
    if err is None:
        json.dump(res, open(done, "w"), indent=1)          # crashed episodes are not saved, so a re-run retries them
    rows.append(res)
    print(f"   -> official success {ok} (dist {d_end:.2f} m, stopped {stopped}, {steps} steps, {pl:.1f} m) "
          f"| {res['seconds']} s", flush=True)
env.close()

ok_rows = [r for r in rows if r.get("error") is None]
summ = {"episodes": len(ok_rows), "crashed": len(rows) - len(ok_rows),
        "official_success": float(np.mean([r["official"]["success"] for r in ok_rows])) if ok_rows else None,
        "official_spl": float(np.mean([r["official"]["spl"] for r in ok_rows])) if ok_rows else None}
json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
