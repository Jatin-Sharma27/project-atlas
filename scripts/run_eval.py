"""Round 4 evaluation: paper stop rule vs ours, scored against hand-labelled targets.

Every (target, seed) pair is run once per stop rule from the SAME start, so differences come from the rule.
Models are loaded once and shared across episodes.

  python scripts/run_eval.py --targets tv sofa plant "dining table" --seeds 0 1 2 --rules paper ours \
      --out outputs/round4/eval --videos 2
"""
import argparse
import csv
import json
import os
import sys
import time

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
p.add_argument("--targets", nargs="+", default=["tv"])
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--rules", nargs="+", default=["paper", "ours"], choices=["paper", "ours"])
p.add_argument("--steps", type=int, default=450)
p.add_argument("--pca", default="models/pca_habitat_24.pt")
p.add_argument("--videos", type=int, default=0, help="record videos for the first N seeds")
p.add_argument("--out", default="outputs/round4/eval")
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
scene = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "habitat-test-scenes", f"{args.scene}.glb")
labels = os.path.join("data", "targets", f"{args.scene}.json")
env = HabitatEnv(scene, seed=0)
lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=args.pca, region_rel_th=0.3)
verifier = TaskVerifier()
rows = []

for target in args.targets:
    gt = GroundTruth(labels, target)
    for seed in args.seeds:
        for rule in args.rules:
            name = f"{args.scene}_{target.replace(' ', '_')}_s{seed}_{rule}"
            env.rng = np.random.default_rng(seed)       # same start for every rule
            env.sim.pathfinder.seed(seed)
            env.reset_good()
            start = env.position.round(3).tolist()
            torch.cuda.reset_peak_memory_stats()
            mapper = AtlasMapper(env.intrinsics, env.width, env.height, pca_path=args.pca, contrastive=(rule == "ours"), lfm=lfm)
            agent = AtlasAgent(env, mapper, verifier, stop_rule=rule, gt=gt, max_steps=args.steps,
                               log_dir=os.path.join(args.out, name + "_log"), log=lambda m: print("   ", m, flush=True))
            print(f"== {name}: start {start}", flush=True)
            t0 = time.time()
            if seed in args.seeds[:args.videos]:
                with imageio.get_writer(os.path.join(args.out, name + ".mp4"), fps=12, codec="libx264", quality=8,
                                        macro_block_size=8) as video:
                    for frame in agent.run(target):
                        video.append_data(frame)
                    for _ in range(24):
                        video.append_data(frame)
                imageio.imwrite(os.path.join(args.out, name + "_final.jpg"), frame)
            else:
                for _ in agent.run(target):
                    pass
            res = agent.result
            res.update(scene=args.scene, seed=seed, start=start, episode=name)
            json.dump(res, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
            flat = {k: v for k, v in res.items() if k != "events"}
            rows.append(flat)
            print(f"   -> success {res['success']}  false_stop {res['false_stop']}  steps {res['steps']}  "
                  f"end {res['end_dist_to_target_m']} m  spl {res['spl']}  ({time.time() - t0:.0f} s)", flush=True)
            del agent, mapper
            torch.cuda.empty_cache()
env.close()

# --- per-episode CSV + per-rule summary ---------------------------------------------------------
keys = sorted({k for r in rows for k in r if not isinstance(r[k], (list, dict))})
with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)


def mean(rs, k):
    xs = [r[k] for r in rs if r.get(k) is not None]
    return round(float(np.mean(xs)), 3) if xs else None


summary = {}
for rule in args.rules:
    rs = [r for r in rows if r["stop_rule"] == rule]
    summary[rule] = {"episodes": len(rs), **{k: mean(rs, k) for k in [
        "success", "false_stop", "miss", "spl", "path_ratio", "steps", "path_length_m", "end_dist_to_target_m",
        "first_seen_step", "clip_top1_on_target_rate", "clip_mean_at_target", "candidate_precision", "vlm_queries",
        "llava_accuracy", "llava_false_yes", "llava_mean_p_target_in_scope", "llava_mean_p_target_absent",
        "llava_evidence_on_target", "seconds", "gpu_mem_peak_gb"]}}
json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
