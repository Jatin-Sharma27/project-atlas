"""Round 6: replay every LLaVA question the agents asked in Round 5 through another VLM (e.g. LLaVA-OneVision 7B).

Questions come from the Round 6 MP3D re-run and the Round 5 apartment/noise runs. The agent logged, for every question, the camera image (first 320 px tile of <episode>_log/vlm/stepNNNN_*.jpg), the crop
box and the ground truth. We re-ask the same question with the same image, so models are compared on identical inputs.

Forms per question:
  asked  - exactly what the agent asked (crop + short question for ours; whole image + long question for the paper rule)
  whole  - for crop questions only: the whole image with the whole-image question (does the crop help?)

Ground truth columns:
  gt_view   - target visible in the camera image (projected labels / boxes, occlusion-checked)
  gt_scope  - a labelled target point lies inside the crop (as logged; undercounts big objects, see Round 5 notes)
  gt_object - the spot being checked IS the target: the approach goal was <= 1 m from the real object
              (crop questions); = gt_view for whole-image questions

  python scripts/replay_vlm.py --model /tmp/llava-ov-7b --tag 7b --out outputs/round6/vlm_replay.csv
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import cv2
import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.vlm import TaskVerifier  # noqa: E402

# Unseen house first, in case time runs out. MP3D from the Round 6 re-run: Round 5 MP3D ground truth was wrong (A50).
GROUPS = ["round6/mp3d", "round5/apartment", "round5/noise_medium", "round5/noise_high"]
FIELDS = ["model", "group", "episode", "variant", "task", "step", "form", "p_logged", "p", "gt_view", "gt_scope",
          "gt_object", "dist_to_candidate_m", "seconds"]


def clean_image(tile, box):
    """Remove the magenta crop box the logger drew on the image (inpaint the 2 px lines)."""
    if box is None:
        return tile
    x0, y0, s = box
    mask = np.zeros(tile.shape[:2], np.uint8)
    cv2.rectangle(mask, (x0, y0), (x0 + s - 1, y0 + s - 1), 255, 7)   # JPEG smears the colour ~3 px
    return cv2.inpaint(tile, mask, 3, cv2.INPAINT_TELEA)


def queries(root):
    for group in GROUPS:
        for path in sorted(glob.glob(os.path.join(root, group, "*.json"))):
            if path.endswith("summary.json"):
                continue
            ep = json.load(open(path))
            if "events" not in ep:
                continue
            name = os.path.basename(path)[:-5]
            vdir = os.path.join(root, group, name + "_log", "vlm")
            approaches = ep["events"].get("approaches", [])
            for q in ep["events"]["vlm"]:
                files = glob.glob(os.path.join(vdir, f"step{q['step']:04d}_*.jpg"))
                if not files:
                    continue
                before = [a for a in approaches if a["step"] <= q["step"]]
                if q["crop"] is not None and before and before[-1].get("dist_to_target_m") is not None:
                    gt_obj = before[-1]["dist_to_target_m"] <= 1.0
                elif q["crop"] is None:
                    gt_obj = q["target_in_view"]
                else:
                    gt_obj = None
                yield group, name, ep, q, files[0], gt_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--out", default="outputs/round6/vlm_replay.csv")
    ap.add_argument("--max-minutes", type=float, default=150)
    ap.add_argument("--dry-run", action="store_true", help="count questions and check images, no model")
    args = ap.parse_args()

    if args.dry_run:
        import collections
        c, g = collections.Counter(), collections.Counter()
        for i, (group, name, ep, q, img_path, gt_obj) in enumerate(queries(args.root)):
            c[(group, "crop" if q["crop"] else "whole")] += 1
            g[("crop" if q["crop"] else "whole", gt_obj, bool(q["target_in_scope"]))] += 1
            if i < 3:
                tile = imageio.imread(img_path)[:, :320, :3]
                out = clean_image(np.ascontiguousarray(tile), q["crop"])
                os.makedirs("outputs/round6", exist_ok=True)
                imageio.imwrite(f"outputs/round6/dryrun_{i}.jpg", np.hstack([tile, out]))
        print("questions:", dict(c))
        print("(form, gt_object, gt_scope):", dict(g))
        return

    done = set()
    if os.path.exists(args.out):
        for r in csv.DictReader(open(args.out)):
            done.add((r["model"], r["episode"], r["step"], r["form"]))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new = not os.path.exists(args.out)
    f = open(args.out, "a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()

    t_load = time.time()
    vlm = TaskVerifier(args.model)
    import torch
    print(f"loaded {args.model} in {time.time() - t_load:.0f} s, GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB",
          flush=True)
    t0, n = time.time(), 0
    for group, name, ep, q, img_path, gt_obj in queries(args.root):
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time budget reached, stopping (resumable)")
            break
        tile = imageio.imread(img_path)[:, :320, :3]
        rgb = clean_image(np.ascontiguousarray(tile), q["crop"])
        forms = [("asked", q["crop"])] + ([("whole", None)] if q["crop"] is not None else [])
        for form, box in forms:
            if (args.tag, name, str(q["step"]), form) in done:
                continue
            ts = time.time()
            if box is None:
                p = vlm.p_yes(rgb, vlm.question(ep["task"], crop=False))
            else:
                x0, y0, s = box
                p = vlm.p_yes(rgb[y0:y0 + s, x0:x0 + s], vlm.question(ep["task"], crop=True))
            w.writerow({"model": args.tag, "group": group, "episode": name, "variant": ep.get("variant"),
                        "task": ep["task"], "step": q["step"], "form": form,
                        "p_logged": q["p_yes"] if form == "asked" else "", "p": round(p, 4),
                        "gt_view": int(q["target_in_view"]), "gt_scope": int(q["target_in_scope"]),
                        "gt_object": "" if gt_obj is None else int(gt_obj),
                        "dist_to_candidate_m": q.get("distance_to_candidate_m", ""),
                        "seconds": round(time.time() - ts, 3)})
            n += 1
            if n % 50 == 0:
                f.flush()
                print(f"{n} answers, {(time.time() - t0) / n:.2f} s each", flush=True)
    f.close()
    print(f"done: {n} new answers in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
