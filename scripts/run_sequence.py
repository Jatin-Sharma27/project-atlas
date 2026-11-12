"""Part 2 (Round 4, ours): one map, many tasks. Does keeping the map when the task changes save effort?

reuse   : one agent and one map; tasks run back to back (TV -> plant -> ...). Each new task re-scores the existing map
          (ATLAS's task re-specification); no new look-around.
scratch : each task is re-run from the exact position + heading where it started in the reuse run, with an empty map
          and a fresh 360-degree look-around, like a robot without memory.
Both use our stop rule and contrastive scoring; success is scored against hand-labelled targets.

  python scripts/run_sequence.py --tasks tv plant "dining table" --seeds 0 1 2 --video-seed 0
"""
import argparse
import csv
import json
import os
import sys

import imageio
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402,F401
from atlas_sim.agent import AtlasAgent  # noqa: E402
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402
from atlas_sim.mapper import AtlasMapper  # noqa: E402
from atlas_sim.metrics import GroundTruth  # noqa: E402
from atlas_sim.vlm import TaskVerifier  # noqa: E402
from core.language_features import LanguageFeaturesManager  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scene", default="apartment_1")
p.add_argument("--tasks", nargs="+", default=["tv", "plant", "dining table"])
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--steps", type=int, default=400, help="step budget per task")
p.add_argument("--pca", default="models/pca_habitat_24.pt")
p.add_argument("--video-seed", type=int, default=None)
p.add_argument("--out", default="outputs/round4/sequence")
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
scene = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "habitat-test-scenes", f"{args.scene}.glb")
labels = os.path.join("data", "targets", f"{args.scene}.json")
env = HabitatEnv(scene, seed=0)
lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=args.pca, region_rel_th=0.3)
verifier = TaskVerifier()
log = lambda m: print("   ", m, flush=True)
rows = []


def new_agent(name, max_steps):
    mapper = AtlasMapper(env.intrinsics, env.width, env.height, pca_path=args.pca, contrastive=True, lfm=lfm)
    return AtlasAgent(env, mapper, verifier, stop_rule="ours", max_steps=max_steps,
                      log_dir=os.path.join(args.out, name + "_log"), log=log)


def record(cond, seed, i, task, res):
    flat = {k: v for k, v in res.items() if k != "events"}
    flat.update(condition=cond, seed=seed, order=i, task=task)
    rows.append(flat)
    print(f"   {cond:7s} task {i} '{task}': success {res['success']}  steps {res['steps']}  path {res['path_length_m']} m"
          f"  end {res['end_dist_to_target_m']} m", flush=True)


for seed in args.seeds:
    env.rng = np.random.default_rng(seed)
    env.sim.pathfinder.seed(seed)
    env.reset_good()
    print(f"== seed {seed}: start {env.position.round(2).tolist()}", flush=True)

    # --- reuse: one agent, one map, tasks back to back --------------------------------------
    agent = new_agent(f"reuse_s{seed}", args.steps)
    starts = []
    writer = imageio.get_writer(os.path.join(args.out, f"reuse_s{seed}.mp4"), fps=12, codec="libx264", quality=8,
                                macro_block_size=8) if seed == args.video_seed else None
    for i, task in enumerate(args.tasks):
        starts.append(env.save_state())
        for frame in agent.run(task, lookaround=(i == 0), gt=GroundTruth(labels, task)):
            if writer:
                writer.append_data(frame)
        if writer:
            for _ in range(24):
                writer.append_data(frame)
        record("reuse", seed, i, task, agent.result)
        json.dump(agent.result, open(os.path.join(args.out, f"reuse_s{seed}_{i}.json"), "w"), indent=1)
    if writer:
        writer.close()
    del agent
    torch.cuda.empty_cache()

    # --- scratch: same start state for each task, empty map --------------------------------
    for i, task in enumerate(args.tasks):
        env.restore_state(starts[i])
        agent = new_agent(f"scratch_s{seed}_{i}", args.steps)
        for _ in agent.run(task, lookaround=True, gt=GroundTruth(labels, task)):
            pass
        record("scratch", seed, i, task, agent.result)
        json.dump(agent.result, open(os.path.join(args.out, f"scratch_s{seed}_{i}.json"), "w"), indent=1)
        del agent
        torch.cuda.empty_cache()
env.close()

keys = sorted({k for r in rows for k in r if not isinstance(r[k], (list, dict))})
with open(os.path.join(args.out, "sequence.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

summary = {}
for cond in ("reuse", "scratch"):
    rs = [r for r in rows if r["condition"] == cond]
    later = [r for r in rs if r["order"] > 0]          # tasks after the first: where reuse can help
    m = lambda xs, k: round(float(np.mean([x[k] for x in xs if x.get(k) is not None])), 3) if xs else None
    summary[cond] = {"tasks": len(rs), "success": m(rs, "success"), "steps": m(rs, "steps"),
                     "path_length_m": m(rs, "path_length_m"), "spl": m(rs, "spl"),
                     "later_tasks_success": m(later, "success"), "later_tasks_steps": m(later, "steps"),
                     "later_tasks_path_m": m(later, "path_length_m")}
json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
