"""Part 2 demo videos: copy chosen episodes into docs/presentation/demo_videos (numbered, named by step, house, task,
rule and outcome) with a .md each (task, words, result, what to watch with timestamps, how to read the screen), and
into docs/presentation/talk/video + a poster frame in talk/img for the deck. Timestamps come from the episode's own
event log (12 frames/s, one frame per agent step), never typed by hand.

  python scripts/part2_demo.py            (the list is DEMOS below; episodes chosen after reading the reports)
"""
import json
import os
import shutil

DEMOS = [  # (number, episode folder, episode name, slug for the deck, why it is here)
    ("10", "outputs/part2/step3", "00824-Dd4bFSTQ8gi_rest_s0_ours", "p2_rest_ours_phrase",
     "Step 3 / A63: our own Part 1 confuser list contains bed, sofa and chair, so for 'place to rest' the answers are "
     "scored as confusers and the map stays dark while couches are in view. Pair with 11."),
    ("11", "outputs/part2/step4", "00824-Dd4bFSTQ8gi_rest_s0_ours+llm", "p2_rest_ours_words",
     "Step 4: same start, the LLM's words (bed, couch, chair, ottoman) with synonym-aware confusers: the couch lights "
     "up, LLaVA confirms it, success."),
    ("12", "outputs/part2/step3", "00824-Dd4bFSTQ8gi_cook_s0_paper", "p2_cook_paper_phrase",
     "The paper's rule given 'place to cook dinner': it stops on the first LLaVA yes, at the wrong place. Pair with 13."),
    ("13", "outputs/part2/step4", "00824-Dd4bFSTQ8gi_cook_s0_ours+llm", "p2_cook_ours_words",
     "Ours + words, same start: oven / stove / microwave scored by CLIP, candidate checked from 2.5 m, success."),
    ("14", "outputs/part2/step4", "00824-Dd4bFSTQ8gi_warm_s0_ours+llm", "p2_warm_ours_words_couch",
     "The decomposition's own failure (A64): the LLM listed 'couch' for 'warm up on a cold evening'. CLIP finds a "
     "couch, LLaVA is right that it IS a couch (P(yes) 0.93), and the robot stops there. The check is right; the word "
     "is wrong."),
]
RULE = {"paper": "ATLAS's rule: stop on the first LLaVA 'yes' (whole image, CLIP-relevant pixels within 2.5 m)",
        "ours": "Our Part 1 rule: contrastive CLIP → walk to candidate → LLaVA on a ~3 m crop from 2.5 m, 2 looks → "
                "final approach"}
SCREEN = ("**Screen:** top left = camera; top middle = CLIP heatmap (blue → red = how well each pixel matches the task "
          "words); top right = what LLaVA's answer rests on (occlusion evidence; magenta box = the crop it was asked "
          "about); middle = top-down map (grey = floor, dots = 3D map coloured by relevance, blue line = path, red arrow "
          "= robot, yellow ★ explore, green ★ relevant goal, magenta ★ candidate being checked, red × rejected, cyan ◆ "
          "real answers, display only); bottom graph: white = distance to the nearest answer, cyan = CLIP's top score, "
          "green bands = an answer is in view, magenta dots = LLaVA P(yes).")
DV, TV, TI = "docs/presentation/demo_videos", "docs/presentation/talk/video", "docs/presentation/talk/img"
for d in (DV, TV, TI):
    os.makedirs(d, exist_ok=True)


def t(step):
    return f"≈{step / 12:.1f} s (step {step})"


rows = []
for num, folder, ep, slug, why in DEMOS:
    r = json.load(open(os.path.join(folder, ep + ".json")))
    rule = r["variant"]
    words = r.get("llm_words")
    house = r["scene"][:5]
    if r["success"]:
        outcome = f"success-{r['end_dist_to_target_m']}m"
        res = f"**Success**, {r['end_dist_to_target_m']} m from the nearest answer" + \
              (f" ({r['nearest_answer'][0]})" if r.get("nearest_answer") else "")
    elif r["false_stop"]:
        outcome = "wrong-stop"
        res = f"**Wrong stop**, {r['end_dist_to_target_m']} m from the nearest answer ({r['end_reason']})"
    else:
        outcome = "out-of-steps"
        res = f"**Out of steps** ({r['steps']}), ended {r['end_dist_to_target_m']} m from the nearest answer"
    task_slug = r["task"].replace("place to ", "").replace(" ", "-")
    name = f"{num}_P2_{house}_{task_slug}_{rule.upper().replace('+LLM', '+WORDS')}_{outcome}"
    ev = r["events"]
    watch = []
    if r.get("first_seen_step") is not None:
        watch.append(f"{t(r['first_seen_step'])}: an answer first in view")
    for a in ev["approaches"][:4]:
        watch.append(f"{t(a['step'])}: candidate picked, {a.get('dist_to_target_m')} m from the nearest answer "
                     f"→ {a.get('outcome', 'still checking at the end')}")
    for q in ev["vlm"][:6]:
        watch.append(f"{t(q['step'])}: LLaVA P(yes) = {q['p_yes']}" + (" (crop)" if q.get("crop") else " (whole image)")
                     + (", an answer inside" if q.get("target_in_scope") else ", no answer inside"))
    if len(ev["vlm"]) > 6:
        watch.append(f"... {len(ev['vlm']) - 6} more LLaVA questions")
    watch.append(f"{t(r['steps'] - 1)}: end ({r['end_reason']})")
    md = [f"# {name}", "",
          f"- **Task:** find **{r['task']}** (HM3D {house}, start {r['seed']})",
          f"- **Given to CLIP / LLaVA:** " + (f"the LLM's words **{', '.join(words)}**" if words else "the phrase itself"),
          f"- **Stop rule:** {RULE[rule.split('+')[0]]}",
          f"- **Result:** {res}, {r['steps']} steps, path {r['path_length_m']} m",
          f"- **Length:** {r['steps'] / 12:.0f} s at 1×",
          f"- **Source:** `{folder}/{ep}.mp4`", "", "## What to watch", ""] + [f"- {w}" for w in watch] + \
         ["", "## Why it's here", "", why, "", SCREEN]
    open(os.path.join(DV, name + ".md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    shutil.copy(os.path.join(folder, ep + ".mp4"), os.path.join(DV, name + ".mp4"))
    shutil.copy(os.path.join(folder, ep + ".mp4"), os.path.join(TV, slug + ".mp4"))
    final = os.path.join(folder, ep + "_final.jpg")
    if os.path.exists(final):
        shutil.copy(final, os.path.join(TI, "poster_" + slug + ".jpg"))
    rows.append(f"| {num} | P2 | {house} | {r['task']} | {rule.replace('+llm', ' + words')} | {res.replace('**', '')} | "
                f"{r['steps'] / 12:.0f} s |")
    print(name)

# README: Part 2 table appended once (replaced on re-run)
readme = os.path.join(DV, "README.md")
s = open(readme, encoding="utf-8").read().split("\n## Part 2 videos")[0].rstrip()
s += ("\n\n## Part 2 videos (abstract tasks, HM3D)\n\nMade by `scripts/part2_demo.py` from the episode logs "
      "(timestamps in each `.md`).\n\n| # | Part | House | Find | Rule | Outcome | Length |\n|---|---|---|---|---|---|---|\n"
      + "\n".join(rows) + "\n")
open(readme, "w", encoding="utf-8").write(s)
