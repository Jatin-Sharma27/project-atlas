"""Which LLaVA question separates the real TV from look-alikes on a tight crop around the candidate?
Crops: real TV (2 views), lampshade, sofa, painting. Questions: 'Is this a tv?' vs 'Is there a tv in this image?'.
Usage: python scripts/diag_crops.py   (GPU job; writes outputs/round4/diag/crops.jpg + crops.json)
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

TASK = "tv"
scene = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "habitat-test-scenes", "apartment_1.glb")
env = HabitatEnv(scene, seed=0)
poses = json.load(open("outputs/labels/apartment_1/poses.json"))


def view(vid):
    p = poses[vid]
    rgb, depth, _ = env.reset(start=np.array(p["position"]), yaw_deg=p["yaw_deg"])
    return rgb, depth


def crop(rgb, depth, u, v, extent=1.2):
    """Square crop around (u, v), sized so ~`extent` metres at that depth fill it (as the agent will do)."""
    z = float(np.median(depth[max(0, v - 2):v + 3, max(0, u - 2):u + 3]))
    side = int(np.clip(extent * env.intrinsics[0] / max(z, 0.3), 64, 240))
    h, w = rgb.shape[:2]
    x0, y0 = int(np.clip(u - side // 2, 0, w - side)), int(np.clip(v - side // 2, 0, h - side))
    return rgb[y0:y0 + side, x0:x0 + side], z


lamp_rgb = imageio.imread("outputs/round2/apartment_1_tv_s0_log/vlm/step0068_no.jpg")[:, :320, :3].copy()
cases = []
r, d = view(34)
cases.append(("tv (view 34)", *crop(r, d, 252, 115)))
r, d = view(58)
cases.append(("tv (view 58)", *crop(r, d, 87, 115)))
cases.append(("sofa (view 34)", *crop(*view(34), 225, 195)))
cases.append(("painting (view 57)", *crop(*view(57), 40, 100)))
cases.append(("plant (view 57)", *crop(*view(57), 157, 150)))
cases.append(("lampshade (r2 step 68, fixed 100 px)", lamp_rgb[40:140, 0:100], None))
env.close()

vlm = TaskVerifier()
rows, tiles = [], []
for name, img, z in cases:
    row = {"crop": name, "depth_m": None if z is None else round(z, 2), "size_px": img.shape[0],
           "p_is_this": round(vlm.p_yes(img, vlm.question(TASK, crop=True)), 3),
           "p_is_there": round(vlm.p_yes(img, f"Is there a {TASK} in this image? Answer yes or no."), 3)}
    rows.append(row)
    print(json.dumps(row), flush=True)
    t = Image.fromarray(img).resize((200, 200))
    dr = ImageDraw.Draw(t)
    dr.rectangle([0, 0, 199, 30], fill=(0, 0, 0))
    dr.text((3, 2), name[:30], fill=(255, 255, 0))
    dr.text((3, 16), f"this {row['p_is_this']:.2f}  there {row['p_is_there']:.2f}", fill=(0, 255, 255))
    tiles.append(np.asarray(t))
imageio.imwrite("outputs/round4/diag/crops.jpg", np.hstack(tiles), quality=90)
json.dump(rows, open("outputs/round4/diag/crops.json", "w"), indent=1)
