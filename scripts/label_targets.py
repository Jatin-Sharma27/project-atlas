"""Hand-label target object positions in a test scene (ground truth for evaluation; the test scenes have no labels).

  render: sample viewpoints, save numbered views with a pixel grid + their poses
      python scripts/label_targets.py render --scene apartment_1 --positions 16
  locate: turn a picked pixel of a saved view into a 3D position (via depth) and save it as a label
      python scripts/label_targets.py locate --scene apartment_1 --view 12 --u 230 --v 110 --label tv

Labels go to data/targets/<scene>.json as {"tv": [[x, y, z], ...], ...} in ATLAS world coordinates (z up).
"""
import argparse
import json
import os
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["render", "locate"])
p.add_argument("--scene", default="apartment_1")
p.add_argument("--positions", type=int, default=16)
p.add_argument("--view", type=int)
p.add_argument("--u", type=int)
p.add_argument("--v", type=int)
p.add_argument("--label")
args = p.parse_args()

scene_path = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "habitat-test-scenes", f"{args.scene}.glb")
work = os.path.join("outputs", "labels", args.scene)
label_file = os.path.join("data", "targets", f"{args.scene}.json")
os.makedirs(work, exist_ok=True)
os.makedirs(os.path.dirname(label_file), exist_ok=True)
env = HabitatEnv(scene_path, seed=123)


def grid(rgb, tag):
    img = Image.fromarray(rgb).resize((640, 480), Image.NEAREST)
    d = ImageDraw.Draw(img)
    for x in range(0, 320, 40):
        d.line([(2 * x, 0), (2 * x, 479)], fill=(255, 255, 0), width=1)
        d.text((2 * x + 2, 2), str(x), fill=(255, 255, 0))
    for y in range(0, 240, 40):
        d.line([(0, 2 * y), (639, 2 * y)], fill=(255, 255, 0), width=1)
        d.text((2, 2 * y + 2), str(y), fill=(255, 255, 0))
    d.rectangle([520, 450, 639, 479], fill=(0, 0, 0))
    d.text((526, 458), tag, fill=(0, 255, 255))
    return np.asarray(img)


if args.mode == "render":
    poses = []
    for i in range(args.positions):
        env.reset_good(tries=20)
        start = env.position.copy()
        for k in range(4):
            rgb, _, _ = env.reset(start=start, yaw_deg=90 * k)
            vid = len(poses)
            poses.append({"view": vid, "position": start.tolist(), "yaw_deg": 90 * k})
            imageio.imwrite(os.path.join(work, f"view{vid:03d}.jpg"), grid(rgb, f"view {vid}"), quality=90)
    json.dump(poses, open(os.path.join(work, "poses.json"), "w"), indent=1)
    # contact sheets of 16 views each, for quick browsing
    for s in range(0, len(poses), 16):
        tiles = [imageio.imread(os.path.join(work, f"view{v:03d}.jpg"))[::2, ::2] for v in range(s, min(s + 16, len(poses)))]
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])
        imageio.imwrite(os.path.join(work, f"sheet_{s // 16}.jpg"), sheet, quality=85)
    print(f"{len(poses)} views -> {work}")
else:
    pose = json.load(open(os.path.join(work, "poses.json")))[args.view]
    rgb, depth, c2w = env.reset(start=np.array(pose["position"]), yaw_deg=pose["yaw_deg"])
    u, v = args.u, args.v
    patch = depth[max(0, v - 2):v + 3, max(0, u - 2):u + 3]
    z = float(np.median(patch[patch > 0])) if (patch > 0).any() else 0.0
    if z <= 0:
        sys.exit("no depth at that pixel (scan hole?) - pick another pixel")
    fx, fy, cx, cy = env.intrinsics
    world = (c2w @ np.array([(u - cx) / fx * z, (v - cy) / fy * z, z, 1.0]))[:3]
    labels = json.load(open(label_file)) if os.path.exists(label_file) else {}
    labels.setdefault(args.label, []).append([round(float(c), 3) for c in world])
    json.dump(labels, open(label_file, "w"), indent=1)
    img = Image.fromarray(rgb).resize((640, 480), Image.NEAREST)
    d = ImageDraw.Draw(img)
    d.ellipse([2 * u - 8, 2 * v - 8, 2 * u + 8, 2 * v + 8], outline=(255, 0, 0), width=3)
    d.text((10, 10), f"{args.label} @ {world.round(2).tolist()}  depth {z:.2f} m", fill=(255, 0, 0))
    img.save(os.path.join(work, f"check_{args.label}_{len(labels[args.label])}.jpg"))
    print(f"{args.label}: {world.round(3).tolist()} (depth {z:.2f} m) -> {label_file}")
env.close()
