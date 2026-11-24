"""Round 4 evaluation: paper stop rule vs ours, scored against hand-labelled targets.

Every (target, seed) pair is run once per stop rule from the SAME start, so differences come from the rule.
Models are loaded once and shared across episodes.

  python scripts/run_eval.py --targets tv sofa plant "dining table" --seeds 0 1 2 --rules paper ours \
      --out outputs/round4/eval --videos 2
"""
import argparse
import csv
import json
import glob
import os
import re
import sys
import time
import traceback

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
p.add_argument("--tasks-file", default=None,
               help="abstract tasks (Part 2): --targets are task ids from this file; the robot gets the task phrase and "
                    "success counts any accepted answer id (data/tasks/<scene>_abstract.json)")
p.add_argument("--seeds", type=int, nargs="+", default=[0])
# Variants: paper rule | ours | ablations (ours without contrastive scoring / without the crop check)
VARIANTS = {"paper": dict(stop_rule="paper", contrastive=False, crop_verify=False),
            "ours": dict(stop_rule="ours", contrastive=True, crop_verify=True),
            "ours-nocontrast": dict(stop_rule="ours", contrastive=False, crop_verify=True),
            "ours-nocrop": dict(stop_rule="ours", contrastive=True, crop_verify=False),
            # Part 2 Step 4: the same two rules, given the LLM's object words instead of the abstract phrase
            "paper+llm": dict(stop_rule="paper", contrastive=False, crop_verify=False, llm=True),
            "ours+llm": dict(stop_rule="ours", contrastive=True, crop_verify=True, llm=True),
            # Part 2 Step 5: imagine before driving. -log renders and asks but decides as ours+llm (measures agreement);
            # +imagine skips a drive when the imagined view is a clear no.
            "ours+llm+imagine-log": dict(stop_rule="ours", contrastive=True, crop_verify=True, llm=True, imagine=True),
            "ours+llm+imagine": dict(stop_rule="ours", contrastive=True, crop_verify=True, llm=True, imagine_gate=True),
            # Part 2 new direction: the same words, minus those a robot-sized LLM (Qwen2.5-1.5B, CPU, before driving)
            # scores as a poor fit for the task (--decomposition-fit; data/tasks/00824-Dd4bFSTQ8gi_decomposed_fit.json)
            "ours+llm+fit": dict(stop_rule="ours", contrastive=True, crop_verify=True, llm=True, fit=True)}
p.add_argument("--rules", nargs="+", default=["paper", "ours"], choices=list(VARIANTS))
p.add_argument("--decomposition", default=None, help="LLM object words per task (scripts/decompose_tasks.py), "
               "used by the +llm variants")
p.add_argument("--decomposition-fit", default=None, help="fit-pruned object words, used by ours+llm+fit")
p.add_argument("--depth-noise", type=float, default=0.0, help="stereo-like depth noise: sigma = k * z^2 (m)")
p.add_argument("--pose-drift", type=float, default=0.0, help="pose-estimate random walk per step (m; x10 deg)")
p.add_argument("--steps", type=int, default=450)
p.add_argument("--pca", default="models/pca_habitat_24.pt")
p.add_argument("--videos", type=int, default=0, help="record videos for the first N seeds")
p.add_argument("--out", default="outputs/round4/eval")
p.add_argument("--start-offset", type=int, default=0,
               help="seed the start sampler with seed+offset (Habitat gives seeds 0 and 1 the same start; A51)")
p.add_argument("--vlm-model", default=None, help="checker VLM (path or HF id); default LLaVA-OneVision 0.5B as in the paper")
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
SD = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets")
if args.scene == "17DRP5sb8fy":   # Matterport3D example house with semantic labels (Round 5)
    scene = os.path.join(SD, "mp3d_example", "17DRP5sb8fy", "17DRP5sb8fy.glb")
    config = os.path.join(SD, "mp3d_example", "mp3d.scene_dataset_config.json")
elif re.match(r"^\d{5}-\w+$", args.scene):  # HM3D v0.2 (Part 2): e.g. 00824-Dd4bFSTQ8gi, in val or minival
    split = next(sp for sp in ("val", "minival", "train")
                 if os.path.isdir(os.path.join(SD, "hm3d", sp, args.scene)))
    scene = glob.glob(os.path.join(SD, "hm3d", split, args.scene, "*.basis.glb"))[0]
    config = glob.glob(os.path.join(SD, "hm3d", split, f"hm3d_annotated_{split}_basis.scene_dataset_config.json"))[0]
elif args.scene.startswith("apt_"):  # ReplicaCAD apartment layouts (Round 7): furniture are objects with exact poses
    scene = args.scene
    config = os.path.join(os.environ["ATLAS_DATA"], "replica_cad", "replicaCAD.scene_dataset_config.json")
else:
    scene, config = os.path.join(SD, "habitat-test-scenes", f"{args.scene}.glb"), None
labels = os.path.join("data", "targets", f"{args.scene}.json")
hm3d = bool(re.match(r"^\d{5}-\w+$", args.scene))   # semantic camera = exact "target in view" (evaluation only; A62)
env = HabitatEnv(scene, seed=0, dataset_config=config, semantic=hm3d,
                 navmesh="static_objects" if args.scene.startswith("apt_") else None)
lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=args.pca, region_rel_th=0.3)
verifier = TaskVerifier(args.vlm_model) if args.vlm_model else TaskVerifier()
rows = []


def run_episode(agent, target, name, seed):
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



TASKS = {t["id"]: t for t in json.load(open(args.tasks_file))["tasks"]} if args.tasks_file else {}
DECOMP = {}
if args.decomposition:
    for x in json.load(open(args.decomposition))["tasks"].values():
        DECOMP[x["task"]] = {"words": x["words"], "drop": x.get("drop", [])}
DECOMP_FIT = {}
if args.decomposition_fit:
    for x in json.load(open(args.decomposition_fit))["tasks"].values():
        DECOMP_FIT[x["task"]] = {"words": x["words"], "drop": x.get("drop", [])}
for target_id in args.targets:
    if TASKS:
        spec = TASKS[target_id]
        target = spec["task"]                                     # what the robot is told
        gt = GroundTruth(labels, target, ids=[i for ids in spec["answers"].values() for i in ids])
    else:
        target, gt = target_id, GroundTruth(labels, target_id)
    for seed in args.seeds:
        for rule in args.rules:
            v = VARIANTS[rule]
            noise = f"_dn{args.depth_noise}_pd{args.pose_drift}" if args.depth_noise or args.pose_drift else ""
            name = f"{args.scene}_{target_id.replace(' ', '_')}_s{seed}_{rule}{noise}"
            done_path = os.path.join(args.out, name + ".json")
            if os.path.exists(done_path):                 # resume: keep finished episodes
                res = json.load(open(done_path))
                rows.append({k: v for k, v in res.items() if k != "events"})
                print(f"== {name}: already done, skipped", flush=True)
                continue
            env.rng = np.random.default_rng(seed)       # same start for every rule
            env.sim.pathfinder.seed(seed + args.start_offset)
            env.reset_good()
            start = env.position.round(3).tolist()
            torch.cuda.reset_peak_memory_stats()
            mapper = AtlasMapper(env.intrinsics, env.width, env.height, pca_path=args.pca,
                                 contrastive=v["contrastive"], lfm=lfm)
            agent = AtlasAgent(env, mapper, verifier, stop_rule=v["stop_rule"], crop_verify=v["crop_verify"], gt=gt,
                               max_steps=args.steps, depth_noise=args.depth_noise, pose_drift=args.pose_drift,
                               noise_seed=seed, log_dir=os.path.join(args.out, name + "_log"),
                               log=lambda m: print("   ", m, flush=True),
                               decomposition=(DECOMP_FIT if v.get("fit") else DECOMP) if v.get("llm") else None,
                               imagine=v.get("imagine", False), imagine_gate=v.get("imagine_gate", False))
            print(f"== {name}: start {start}", flush=True)
            t0 = time.time()
            try:
                run_episode(agent, target, name, seed)
            except Exception:                             # one crashed episode must not end the batch (A49)
                traceback.print_exc()
                print(f"   -> CRASHED, episode skipped", flush=True)
                del agent, mapper
                torch.cuda.empty_cache()
                continue
            res = agent.result
            res.update(scene=args.scene, seed=seed, start=start, episode=name, variant=rule, task_id=target_id,
                       llm_words=(DECOMP_FIT if v.get("fit") else DECOMP).get(target, {}).get("words") if v.get("llm") else None)
            if res.get("end_position") is not None:               # which accepted answer it ended nearest
                res["nearest_answer"] = list(gt.nearest(res["end_position"][:2]))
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
    rs = [r for r in rows if r["variant"] == rule]
    summary[rule] = {"episodes": len(rs), **{k: mean(rs, k) for k in [
        "success", "false_stop", "miss", "spl", "path_ratio", "steps", "path_length_m", "end_dist_to_target_m",
        "first_seen_step", "clip_top1_on_target_rate", "clip_mean_at_target", "candidate_precision", "vlm_queries",
        "llava_accuracy", "llava_false_yes", "llava_mean_p_target_in_scope", "llava_mean_p_target_absent",
        "llava_evidence_on_target", "seconds", "gpu_mem_peak_gb"]}}
json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
