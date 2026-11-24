"""Part 2 Step 2 check (CPU, before any abstract run): can the robot actually succeed on every accepted answer?

For each accepted answer object: the walkable point nearest it, its gap to the object's footprint (must be <= 2 m, the
success radius), and the shortest walk from each of the 3 Step 1/3 starts (seed + offset 10) to it. An answer no start
can reach within 2 m would make a task impossible, which must be known before results, not discovered after.

  python scripts/check_answers_reachable.py [--scene 00824-Dd4bFSTQ8gi] -> outputs/part2/step2/reachability.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402,F401
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402
from atlas_sim.metrics import SUCCESS_RADIUS, GroundTruth  # noqa: E402
from atlas_sim.frames import habitat_to_atlas  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scene", default="00824-Dd4bFSTQ8gi")
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--start-offset", type=int, default=10)
args = p.parse_args()

SD = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "hm3d")
split = next(sp for sp in ("val", "minival") if os.path.isdir(os.path.join(SD, sp, args.scene)))
env = HabitatEnv(glob.glob(os.path.join(SD, split, args.scene, "*.basis.glb"))[0], seed=0,
                 dataset_config=glob.glob(os.path.join(SD, split, f"hm3d_annotated_{split}_basis.scene_dataset_config.json"))[0])
starts = []
for s in args.seeds:                              # the same starts run_eval.py uses
    env.rng = np.random.default_rng(s)
    env.sim.pathfinder.seed(s + args.start_offset)
    env.reset_good()
    starts.append(np.asarray(env.position))

labels = f"data/targets/{args.scene}.json"
tasks = json.load(open(f"data/tasks/{args.scene}_abstract.json"))["tasks"]
out = {"scene": args.scene, "starts_atlas": [habitat_to_atlas(s).round(2).tolist() for s in starts], "tasks": {}}
for t in tasks:
    rows = []
    for cat, ids in t["answers"].items():
        for oid in ids:
            g = GroundTruth(labels, t["task"], ids=[oid])
            goal = env.snap_goal(g.pts[0][:2])
            gap = g.dist_xy(habitat_to_atlas(goal)[:2]) if goal is not None else None
            walks = [round(env.geodesic(s, goal), 1) if goal is not None else None for s in starts]
            ok = gap is not None and gap <= SUCCESS_RADIUS and any(w is not None and np.isfinite(w) for w in walks)
            rows.append({"category": cat, "id": oid, "gap_to_walkable_m": None if gap is None else round(gap, 2),
                         "walk_from_starts_m": walks, "reachable": bool(ok)})
    out["tasks"][t["id"]] = {"task": t["task"], "answers": rows,
                             "task_possible": any(r["reachable"] for r in rows)}
    print(f"{t['id']:7s} possible={out['tasks'][t['id']]['task_possible']}")
    for r in rows:
        print("   ", r)
env.close()
# 00824 keeps its Step 2 path; the other scenes (more-scenes study) go next to their category lists
f = "outputs/part2/step2/reachability.json" if args.scene == "00824-Dd4bFSTQ8gi" else f"outputs/part2/scenes/{args.scene}_reachability.json"
os.makedirs(os.path.dirname(f), exist_ok=True)
json.dump(out, open(f, "w"), indent=1)
