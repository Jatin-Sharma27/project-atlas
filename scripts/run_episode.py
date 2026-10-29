"""Run one ATLAS episode in Habitat and record a demo video.

Example:
  python scripts/run_episode.py --scene apartment_1 --task sofa --out outputs/demos/sofa.mp4
  python scripts/run_episode.py --scene apartment_1 --task bed --switch 220:sink     # change the task mid-run
"""
import argparse
import json
import os
import sys

import imageio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402
from atlas_sim.agent import AtlasAgent  # noqa: E402
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402
from atlas_sim.mapper import AtlasMapper  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scene", default="apartment_1", help="test scene name, or a path to a .glb")
p.add_argument("--task", required=True, help="object/place to find, e.g. 'sofa'")
p.add_argument("--switch", action="append", default=[], help="STEP:TASK, change the task at that step")
p.add_argument("--steps", type=int, default=500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--start", type=float, nargs=3, default=None, help="Habitat start position x y z")
p.add_argument("--yaw", type=float, default=None)
p.add_argument("--pca", default="models/pca_habitat_24.pt")
p.add_argument("--pca-dim", type=int, default=24)
p.add_argument("--map-every", type=int, default=4)
p.add_argument("--no-vlm", action="store_true")
p.add_argument("--confirm", type=int, default=2, help="consecutive VLM 'yes' answers needed to stop (round 1: 1)")
p.add_argument("--approach-dist", type=float, default=1.5, help="how close to walk to a candidate before asking")
p.add_argument("--stuck-steps", type=int, default=20, help="steps without progress before dropping a goal (0 = off)")
p.add_argument("--fps", type=int, default=12)
p.add_argument("--out", default=None)
args = p.parse_args()

scene = args.scene if args.scene.endswith(".glb") else os.path.join(
    os.environ["ATLAS_DATA"], "scene_datasets", "habitat-test-scenes", f"{args.scene}.glb")
out = args.out or f"outputs/demos/{os.path.basename(scene)[:-4]}_{args.task.replace(' ', '_')}_s{args.seed}.mp4"
os.makedirs(os.path.dirname(out), exist_ok=True)

env = HabitatEnv(scene, seed=args.seed)
if args.start is not None:
    env.reset(start=args.start, yaw_deg=args.yaw)
else:
    env.reset_good()
mapper = AtlasMapper(env.intrinsics, env.width, env.height, pca_path=args.pca, pca_dim=args.pca_dim)
verifier = None
if not args.no_vlm:
    from atlas_sim.vlm import TaskVerifier
    verifier = TaskVerifier()
agent = AtlasAgent(env, mapper, verifier, map_every=args.map_every, max_steps=args.steps, confirm=args.confirm,
                   stuck_steps=args.stuck_steps or 10**9, approach_dist=args.approach_dist, log_dir=out[:-4] + "_log")
schedule = {int(s.split(":")[0]): s.split(":", 1)[1] for s in args.switch}

start = env.position.round(3).tolist()
print(f"scene {os.path.basename(scene)}  task '{args.task}'  start {start}", flush=True)
with imageio.get_writer(out, fps=args.fps, codec="libx264", quality=8, macro_block_size=8) as video:
    for i, frame in enumerate(agent.run(args.task, schedule)):
        video.append_data(frame)
        if i % 50 == 0:
            print(f"  step {i}", flush=True)
    for _ in range(args.fps * 2):          # hold the final frame for 2 s
        video.append_data(frame)
imageio.imwrite(out[:-4] + "_final.jpg", frame)

agent.result.update(scene=os.path.basename(scene), seed=args.seed, start=start, video=out, pca=args.pca)
with open(out[:-4] + ".json", "w") as f:
    json.dump(agent.result, f, indent=2)
print(json.dumps({k: v for k, v in agent.result.items() if k != "events"}, indent=2))
env.close()
