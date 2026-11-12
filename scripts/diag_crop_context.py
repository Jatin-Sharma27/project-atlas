"""How much context must a crop keep for LLaVA to recognise the target, while still rejecting look-alikes?
P(yes) for 'Is there a tv in this image?' on crops covering E metres of scene around each candidate.
Usage: python scripts/diag_crop_context.py   (GPU job; writes outputs/round4/diag/crop_context.json + .jpg)
"""
import json
import os
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402,F401
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402
from atlas_sim.vlm import TaskVerifier  # noqa: E402

TASK, EXTENTS = "tv", [1.2, 2.0, 3.0, 4.0]
scene = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "habitat-test-scenes", "apartment_1.glb")
env = HabitatEnv(scene, seed=0)
poses = json.load(open("outputs/labels/apartment_1/poses.json"))
fx = env.intrinsics[0]


def render(vid):
    p = poses[vid]
    rgb, depth, _ = env.reset(start=np.array(p["position"]), yaw_deg=p["yaw_deg"])
    return rgb, depth


def crop(rgb, u, v, side):
    h, w = rgb.shape[:2]
    side = int(min(side, h))
    x0, y0 = int(np.clip(u - side // 2, 0, w - side)), int(np.clip(v - side // 2, 0, h - side))
    return rgb[y0:y0 + side, x0:x0 + side]


# (name, rgb, u, v, depth at candidate)
smoke = imageio.imread("outputs/round4/smoke/apartment_1_tv_s0_ours_log/vlm/step0076_no.jpg")[:, :320, :3].copy()
lamp = imageio.imread("outputs/round2/apartment_1_tv_s0_log/vlm/step0068_no.jpg")[:, :320, :3].copy()
r34, d34 = render(34)
r57, d57 = render(57)
cases = [("TV at 2.0 m (agent, smoke run)", smoke, 197, 107, 2.0),
         ("TV at 3.8 m (view 34)", r34, 252, 115, 3.8),
         ("sofa at 1.1 m (view 34)", r34, 225, 200, 1.1),
         ("lampshade (~1.5 m, r2 step 68)", lamp, 50, 90, 1.5),
         ("painting at 2.3 m (view 57)", r57, 40, 100, 2.3),
         ("plant at 2.3 m (view 57)", r57, 157, 150, 2.3)]
env.close()

vlm = TaskVerifier()
q = f"Is there a {TASK} in this image? Answer yes or no."
rows, strips = [], []
for name, rgb, u, v, z in cases:
    row = {"case": name}
    tiles = []
    for e in EXTENTS:
        side = int(np.clip(e * fx / z, 96, 240))
        c = crop(rgb, u, v, side)
        p = vlm.p_yes(c, q)
        row[f"p@{e}m"] = round(p, 3)
        t = Image.fromarray(c).resize((160, 160))
        ImageDraw.Draw(t).text((3, 3), f"{e} m: {p:.2f}", fill=(255, 255, 0))
        tiles.append(np.asarray(t))
    row["p_whole"] = round(vlm.p_yes(rgb, q), 3)
    rows.append(row)
    strips.append(np.hstack(tiles))
    print(json.dumps(row), flush=True)
imageio.imwrite("outputs/round4/diag/crop_context.jpg", np.vstack(strips), quality=90)
json.dump(rows, open("outputs/round4/diag/crop_context.json", "w"), indent=1)
