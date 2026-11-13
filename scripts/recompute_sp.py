"""Recompute the shortest path (for SPL) of finished episodes after a label change (A54: the MP3D sectional relabelled
'chair' -> 'sofa'). Needs Habitat (CPU only). Writes <dir>/shortest_paths.json {episode: metres}; scripts/rescore.py
uses it instead of the stale value saved in the episode file.

  python scripts/recompute_sp.py outputs/round6/mp3d --scene 17DRP5sb8fy --tasks sofa chair
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402
from atlas_sim.metrics import GroundTruth  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--scene", default="17DRP5sb8fy")
p.add_argument("--tasks", nargs="+", required=True)
args = p.parse_args()
SD = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "mp3d_example")
env = HabitatEnv(os.path.join(SD, args.scene, f"{args.scene}.glb"), dataset_config=os.path.join(
    SD, "mp3d.scene_dataset_config.json"))
out = {}
for f in sorted(glob.glob(os.path.join(args.dir, "*.json"))):
    ep = json.load(open(f))
    if ep.get("task") not in args.tasks or "start" not in ep:
        continue
    gt = GroundTruth(os.path.join("data", "targets", f"{args.scene}.json"), ep["task"])
    env.reset(ep["start"], yaw_deg=0)
    out[ep["episode"]] = round(gt.shortest_path(env, ep["start"]), 2)
    print(ep["episode"], ep.get("shortest_path_m"), "->", out[ep["episode"]])
json.dump(out, open(os.path.join(args.dir, "shortest_paths.json"), "w"), indent=1)
env.close()
