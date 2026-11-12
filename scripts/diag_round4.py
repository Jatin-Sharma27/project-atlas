"""Round 4 offline check on known frames: does contrastive CLIP scoring remove the false alarms (lampshade, sofa) while
keeping the real TV? And what does LLaVA's 'yes' rest on? Writes one comparison image per frame + a table.

Usage: python scripts/diag_round4.py   (GPU job; writes outputs/round4/diag/)
"""
import json
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import atlas_sim  # noqa: E402
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402
from atlas_sim.metrics import GroundTruth, clip_at, clip_top1_hit  # noqa: E402
from atlas_sim.semantics import negatives_for, set_vocabulary  # noqa: E402
from atlas_sim.viz import relevancy_overlay  # noqa: E402
from atlas_sim.vlm import TaskVerifier  # noqa: E402
from core.language_features import LanguageFeaturesManager  # noqa: E402

OUT = "outputs/round4/diag"
os.makedirs(OUT, exist_ok=True)
TASK = "tv"
scene = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets", "habitat-test-scenes", "apartment_1.glb")
gt = GroundTruth("data/targets/apartment_1.json", TASK)

# Frames: saved VLM images (left 320 px = what LLaVA saw) + clean renders of the labelling poses where the TV is visible.
frames = {}
for name, path in [("r2_lampshade", "outputs/round2/apartment_1_tv_s0_log/vlm/step0068_no.jpg"),
                   ("r2_sofa", "outputs/round2/apartment_1_tv_s0_log/vlm/step0036_no.jpg"),
                   ("r2_painting", "outputs/round2/apartment_1_tv_s0_log/vlm/step0420_no.jpg"),
                   ("r3_sofa_yes", "outputs/round3/apartment_1_tv_s0_log/vlm/step0037_yes.jpg")]:
    if os.path.exists(path):
        frames[name] = (imageio.imread(path)[:, :320, :3].copy(), None)
env = HabitatEnv(scene, seed=0)
poses = json.load(open("outputs/labels/apartment_1/poses.json"))
for vid in (34, 58):
    pose = poses[vid]
    rgb, depth, c2w = env.reset(start=np.array(pose["position"]), yaw_deg=pose["yaw_deg"])
    frames[f"tv_view{vid}"] = (rgb, gt.project(c2w, depth, env.intrinsics))
env.close()

lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path="models/pca_habitat_24.pt")
vlm = TaskVerifier()


def clip_rel(rgb, negatives):
    set_vocabulary(lfm, TASK, negatives)
    color = torch.from_numpy(rgb).cuda().float().permute(2, 0, 1) / 255
    with torch.no_grad():
        _, full = lfm.get_features(color)
        return lfm.clipdino.get_relevancy(full.unsqueeze(0))[0][1].float().cpu().numpy()


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 319, 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(im)


rows = []
for name, (rgb, tv_uv) in frames.items():
    r2 = clip_rel(rgb, ())
    rc = clip_rel(rgb, negatives_for(TASK))
    yes, answer, p_img = vlm.ask(rgb, TASK)
    wmap = vlm.window_map(rgb, TASK)
    emap, _ = vlm.evidence_map(rgb, TASK)
    row = {"frame": name, "tv_visible": bool(tv_uv),
           "clip2_max": round(float(r2.max()), 3), "clip2_trigger_pct": round(100 * float((r2 > 0.6).mean()), 2),
           "clipC_max": round(float(rc.max()), 3), "clipC_trigger_pct": round(100 * float((rc > 0.6).mean()), 2),
           "llava_p_yes": round(p_img, 3), "llava_answer": answer, "llava_window_max": round(float(wmap.max()), 3)}
    if tv_uv:
        row.update(clip2_at_tv=round(clip_at(r2, tv_uv[0]), 3), clipC_at_tv=round(clip_at(rc, tv_uv[0]), 3),
                   clip2_top1_on_tv=clip_top1_hit(r2, tv_uv), clipC_top1_on_tv=clip_top1_hit(rc, tv_uv))
    rows.append(row)
    em = emap / max(emap.max(), 1e-6)
    tiles = [label(rgb, name), label(relevancy_overlay(rgb, r2), f"CLIP tv-vs-background (max {r2.max():.2f})"),
             label(relevancy_overlay(rgb, rc), f"CLIP contrastive (max {rc.max():.2f})"),
             label(relevancy_overlay(rgb, wmap), f"LLaVA where: max P(yes) {wmap.max():.2f}"),
             label(relevancy_overlay(rgb, em), f"LLaVA why: P(yes) {p_img:.2f}")]
    if tv_uv:
        u, v = tv_uv[0]
        tiles[0] = tiles[0].copy()
        tiles[0][max(0, v - 1):v + 2, max(0, u - 12):u + 13] = (0, 255, 0)
        tiles[0][max(0, v - 12):v + 13, max(0, u - 1):u + 2] = (0, 255, 0)
    imageio.imwrite(os.path.join(OUT, f"{name}.jpg"), np.hstack(tiles), quality=90)
    print(json.dumps(row), flush=True)

json.dump(rows, open(os.path.join(OUT, "diag.json"), "w"), indent=1)
