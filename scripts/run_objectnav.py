"""Official HM3D ObjectNav v2 episodes (Habitat, val split) with our ATLAS port: paper's stop rule vs ours.

Why: our earlier starts, targets, success radius and answer lists were our own choices. Here they come from the
published benchmark (Batra et al. 2020, "ObjectNav Revisited"; HM3D-Semantics v0.2 episodes,
dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip):
  - start position and heading: the episode's own
  - target: the episode's category (chair, bed, plant, toilet, tv_monitor, sofa); the robot is told the plain word
  - goal objects: the episode file's goal instances (by object id), not our labels
  - success (official): the robot stops with geodesic distance <= 0.1 m to the nearest goal view point (view points
    are the official positions within 1 m of the object from which it is visible); SPL with the episode's own
    geodesic start distance (Anderson et al. 2018)
  - step limit 500 (official)
Kept from our port (stated as deviations): ATLAS's camera (320x240, 90 deg HFOV, 1.25 m), our action sizes (0.25 m,
10 deg), local map radius 6 m and planner relevance thresholds 0.3 / 0.5 (A85), single-floor houses only.
Motion: --local-planner navmesh (Habitat path follower; exploration samples the navmesh, privileged) or atlas
(ATLAS's motion-primitive planner on the robot's own map; exploration = nearest frontier of that map).

  python scripts/run_objectnav.py --scene 00824-Dd4bFSTQ8gi --rules paper ours --out outputs/objectnav/00824-Dd4bFSTQ8gi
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
import imageio
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402,F401
from atlas_sim.agent import AtlasAgent  # noqa: E402
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402
from atlas_sim.local_planner import AtlasLocalPlanner  # noqa: E402
from atlas_sim.mapper import AtlasMapper  # noqa: E402
from atlas_sim.metrics import GroundTruth  # noqa: E402
from atlas_sim.vlm import TaskVerifier  # noqa: E402
from core.language_features import LanguageFeaturesManager  # noqa: E402

VARIANTS = {"paper": dict(stop_rule="paper", contrastive=False, crop_verify=False),
            "ours": dict(stop_rule="ours", contrastive=True, crop_verify=True),
            # ablation (30 Nov): the paper's check decides, then our final drive to --final-dist (check vs drive)
            "paperfinal": dict(stop_rule="paper", contrastive=False, crop_verify=False, paper_approach=True)}
WORD = {"chair": "chair", "bed": "bed", "plant": "plant", "toilet": "toilet", "tv_monitor": "tv", "sofa": "sofa"}

p = argparse.ArgumentParser()
p.add_argument("--scene", required=True, help="e.g. 00824-Dd4bFSTQ8gi")
p.add_argument("--episodes", default="data/objectnav_hm3d_v2", help="folder with <hash>.json.gz (official val content)")
p.add_argument("--rules", nargs="+", default=["paper", "ours"], choices=list(VARIANTS))
p.add_argument("--steps", type=int, default=500)
p.add_argument("--success-distance", type=float, default=0.1)
p.add_argument("--limit", type=int, default=0, help="N episodes evenly spaced through the file (0 = all)")
p.add_argument("--videos", type=int, default=0, help="record videos for the first N episodes")
p.add_argument("--pca", default=os.path.join("third_party", "atlas", "models", "ipca_coco_indoor_24.pt"),
               help="default: the paper's released PCA (rounds 1-7 used our Habitat refit models/pca_habitat_24.pt, A6)")
p.add_argument("--local-planner", choices=["navmesh", "atlas"], default="navmesh",
               help="navmesh = Habitat follower (privileged); atlas = the paper's motion-primitive planner on the robot's map")
p.add_argument("--robot-size", type=float, default=0.67,
               help="atlas planner footprint diameter: Clearpath Jackal 508 x 430 mm -> circumscribed radius 0.334 m "
                    "(upstream yaml 1.2 m cannot pass 0.9 m doors; paper's 0.7 m radius is the r* parameter)")
p.add_argument("--final-dist", type=float, default=0.7,
               help="ours: after the check says yes, drive to this distance from the object (official success needs the "
                    "robot within ~1 m of it: view points <= 1 m + 0.1 m; the port's 1.2 m stopped 1.11-1.14 m away)")
p.add_argument("--vlm-quant", choices=["fp16", "4bit"], default="fp16",
               help="4bit = LLaVA-OV 0.5B loaded exactly as upstream (bitsandbytes NF4)")
p.add_argument("--local-map-radius", type=float, default=6.0,
               help="R_map: 6 m = our AtlasMapper default used in all runs up to v3 (A85); paper Table 2: 10 m")
p.add_argument("--region-rel", type=float, default=0.3,
               help="region relevance threshold for planner nodes: ours 0.3 (A85); released local_planner.yaml: 0")
p.add_argument("--object-rel", type=float, default=0.5,
               help="object relevance threshold: ours 0.5 (A85); released local_planner.yaml: 0")
p.add_argument("--replan-every", type=int, default=2,
               help="discrete planner every N map updates: 2 = ~0.5 Hz (A85); 5 = the paper's 0.2 Hz (Sec. III.C)")
p.add_argument("--explore-v4", action="store_true",
               help="L13 fix: look at frontiers from 1.75 m back, clear obstacle cells that depth rays pass through")
p.add_argument("--out", required=True)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

h = args.scene.split("-", 1)[1]
D = json.load(gzip.open(os.path.join(args.episodes, f"{h}.json.gz")))
episodes = D["episodes"]
if args.limit and args.limit < len(episodes):        # evenly spaced through the file (it is grouped by start/category)
    episodes = [episodes[i] for i in np.unique(np.linspace(0, len(episodes) - 1, args.limit).round().astype(int))]
SD = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "hm3d")
split = next(sp for sp in ("val", "minival") if os.path.isdir(os.path.join(SD, sp, args.scene)))
env = HabitatEnv(glob.glob(os.path.join(SD, split, args.scene, "*.basis.glb"))[0], seed=0, semantic=True,
                 dataset_config=glob.glob(os.path.join(SD, split, f"hm3d_annotated_{split}_basis.scene_dataset_config.json"))[0])
lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=args.pca, region_rel_th=args.region_rel)
verifier = TaskVerifier(quant=args.vlm_quant)
print(f"== stop-check model: LLaVA-OV 0.5B {verifier.quant}", flush=True)
labels = os.path.join("data", "targets", f"{args.scene}.json")


def goals_of(cat):
    return D["goals_by_category"][f"{h}.basis.glb_{cat}"]


def geodesic_to_viewpoints(pos, goals):
    """Official DistanceToGoal: geodesic from pos to the nearest view point of any goal instance."""
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_start = np.asarray(pos, dtype=np.float32)
    path.requested_ends = [np.asarray(v["agent_state"]["position"], dtype=np.float32)
                           for g in goals for v in g["view_points"]]
    return float(path.geodesic_distance) if env.sim.pathfinder.find_path(path) else float("inf")


rows = []
for k, ep in enumerate(episodes):
    cat = ep["object_category"]
    goals = goals_of(cat)
    gt = GroundTruth(labels, WORD[cat], ids=sorted({g["object_id"] for g in goals}))
    q = ep["start_rotation"]                               # [x, y, z, w], rotation about +y
    yaw = math.degrees(2 * math.atan2(q[1], q[3]))
    for rule in args.rules:
        v = VARIANTS[rule]
        name = f"{args.scene}_ep{ep['episode_id']}_{cat}_{rule}" + ("_atlasLP" if args.local_planner == "atlas" else "")
        done = os.path.join(args.out, name + ".json")
        if os.path.exists(done):
            rows.append(json.load(open(done)))
            print(f"== {name}: already done", flush=True)
            continue
        env.reset(ep["start_position"], yaw_deg=yaw)
        d0_check = geodesic_to_viewpoints(env.sim.get_agent(0).get_state().position, goals)
        torch.cuda.reset_peak_memory_stats()
        mapper = AtlasMapper(env.intrinsics, env.width, env.height, pca_path=args.pca, contrastive=v["contrastive"], lfm=lfm,
                             local_map_radius=args.local_map_radius, region_rel_th=args.region_rel,
                             object_rel_th=args.object_rel)
        lp = AtlasLocalPlanner(env, robot_size=args.robot_size) if args.local_planner == "atlas" else None
        agent = AtlasAgent(env, mapper, verifier, stop_rule=v["stop_rule"], crop_verify=v["crop_verify"], gt=gt,
                           max_steps=args.steps, final_dist=args.final_dist, paper_upstream=True,
                           paper_approach=v.get("paper_approach", False), explore_v4=args.explore_v4,
                           replan_every=args.replan_every, log=lambda m: print("   ", m, flush=True), local_planner=lp)
        print(f"== {name}: '{WORD[cat]}', geodesic {ep['info']['geodesic_distance']:.2f} m (recomputed {d0_check:.2f})", flush=True)
        t0 = time.time()
        try:
            if k < args.videos:
                with imageio.get_writer(os.path.join(args.out, name + ".mp4"), fps=12, codec="libx264", quality=8,
                                        macro_block_size=8) as vid:
                    for fr in agent.run(WORD[cat]):
                        vid.append_data(fr)
            else:
                for _ in agent.run(WORD[cat]):
                    pass
        except Exception:
            traceback.print_exc()
            print("   -> CRASHED, episode skipped", flush=True)
            del agent, mapper
            torch.cuda.empty_cache()
            continue
        res = agent.result
        end = env.sim.get_agent(0).get_state().position
        d_end = geodesic_to_viewpoints(end, goals)
        stopped = bool(res.get("stopped_found"))                   # the agent called stop, claiming the target
        ok = bool(stopped and d_end <= args.success_distance)
        g0 = ep["info"]["geodesic_distance"]
        pl = float(res.get("path_length_m") or 0.0)
        res["local_planner"] = lp.summary() if lp else "navmesh"
        res["habitat_collisions"] = res.get("collision_steps")
        res.update(scene=args.scene, episode=name, episode_id=ep["episode_id"], category=cat, word=WORD[cat],
                   variant=rule, start=list(map(float, ep["start_position"])),
                   official={"success": ok, "stopped": stopped, "dist_to_goal_m": round(d_end, 3),
                             "geodesic_start_m": g0, "spl": round(ok * g0 / max(pl, g0), 4) if ok else 0.0,
                             "success_distance_m": args.success_distance, "max_steps": args.steps,
                             "final_dist_m": args.final_dist, "vlm": verifier.quant,
                             "exploration": "own-map frontiers" if lp else "navmesh samples",
                             "pca": os.path.basename(args.pca),
                             "local_map_radius_m": args.local_map_radius, "region_rel": args.region_rel,
                             "object_rel": args.object_rel, "replan_every_maps": args.replan_every,
                             "explore_v4": args.explore_v4,
                             "paper_rule": "upstream check_termination (0.7, 6 m, every 11th map, upstream question)"})
        json.dump(res, open(done, "w"), indent=1)
        rows.append(res)
        print(f"   -> official success {ok} (dist to view point {d_end:.2f} m, stopped {stopped}) | port success "
              f"{res['success']} | {time.time() - t0:.0f} s", flush=True)
        del agent, mapper
        torch.cuda.empty_cache()
env.close()

summ = {}
for rule in args.rules:
    rs = [r for r in rows if r["variant"] == rule]
    summ[rule] = {"episodes": len(rs), "official_success": float(np.mean([r["official"]["success"] for r in rs])) if rs else None,
                  "official_spl": float(np.mean([r["official"]["spl"] for r in rs])) if rs else None,
                  "port_success_2m": float(np.mean([r["success"] for r in rs])) if rs else None}
json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
