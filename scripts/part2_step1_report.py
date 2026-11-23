"""Part 2, Step 1 report: the unchanged Part 1 port on HM3D scene 00824 (the ATLAS paper's scene). CPU only.

  python scripts/part2_step1_report.py [--folder outputs/part2/step1]
    -> <folder>/report.json, <folder>/report.md, outputs/plots/part2_step1_outcomes.png, part2_step1_per_target.png

Every number, where it comes from and why it is here (see also docs/rounds.md, "Metric sources"):
  success (end within 2 m of a target object)   Anderson et al. 2018 (ObjectNav convention); same rule as Part 1
  false stop / miss                             ours (Part 1): a stop that is wrong vs. never stopping; they need
                                                different fixes, so success alone hides which one happens
  Wilson 95% interval                           Wilson 1927; correct at small n and near 0% / 100%
  paired difference, cluster bootstrap 95% CI   Efron & Tibshirani 1993; starts < 1 m apart are one cluster
  exact McNemar p                               McNemar 1947; same episodes for both rules -> paired test
  SPL                                           Anderson et al. 2018: success weighted by shortest / actual path
  competitive ratio SP / PL on successes        ATLAS paper Table 3 (0.59, real robot); its own efficiency metric
  peak GPU memory                               ATLAS paper Table 6 measures it on this very scene (9.68 GB with 2 m
                                                submaps); ours also holds CLIP and LLaVA, so it is an upper bound
  failure type of a wrong stop                  ours: "target in view but stopped > 2 m away" (stopped short) vs.
                                                "target not in view" (wrong object); visibility from HM3D object ids
  first seen step, CLIP top-1 on target,        ours (Part 1 diagnostics): where in the pipeline an episode is lost:
  LLaVA accuracy                                never seen, seen but not ranked, or ranked but misjudged
"""
import argparse
import json
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from make_plots import COL, INK, INK2, NAME, SURFACE, fig_per_target, load, plt, save  # noqa: E402
from stats import outcomes, paired, start_clusters, wilson  # noqa: E402

ATLAS_SP_RATIO, ATLAS_GPU_GB_2M = 0.59, 9.68
STRUCTURE = {"wall", "floor", "ceiling", "door frame", "window frame", "beam", "ceiling lamp", "door", "window",
             "unknown", "fire alarm", "ceiling duct", "wall panel", "decoration", "rug", "carpet", "wall lamp",
             "light switch", "outlet", "vent"}

p = argparse.ArgumentParser()
p.add_argument("--folder", default="outputs/part2/step1")
p.add_argument("--scene", default="00824-Dd4bFSTQ8gi")
args = p.parse_args()

rows = load(args.folder)
objs = json.load(open(f"data/targets/{args.scene}_objects.json"))
C = np.array([o["center"][:2] for o in objs])


def beside(pos):
    """the nearest labelled non-structural objects to where the robot stopped (what it took for the target)"""
    d = np.linalg.norm(C - np.asarray(pos[:2]), axis=1)
    return [(objs[i]["category"], round(float(d[i]), 1)) for i in np.argsort(d) if objs[i]["category"] not in STRUCTURE][:3]


def kind(r):
    if r["success"]:
        return "success"
    if not r["false_stop"]:
        return "out of steps"
    vis = r["series"]["vis"]
    return "stopped short (target in view)" if any(vis[-3:]) else "wrong object (target not in view)"


KINDS = ["success", "stopped short (target in view)", "wrong object (target not in view)", "out of steps"]
rules = [v for v in ("paper", "ours") if any(r["variant"] == v for r in rows)]
rng = np.random.default_rng(0)

# --- headline: success with intervals, paired difference --------------------------------------------------------
oc = outcomes(args.folder)
cl = start_clusters(oc)
rep = {"scene": args.scene, "folder": args.folder, "episodes": len(rows), "start_clusters": cl, "rules": {}}
for v in rules:
    rs = [r for r in rows if r["variant"] == v]
    k, n = sum(r["success"] for r in rs), len(rs)
    succ = [r for r in rs if r["success"]]
    ratios = [r["path_ratio"] for r in succ if r.get("path_ratio") is not None]
    spl = [r["spl"] for r in rs if r.get("spl") is not None]
    mean = lambda key, xs=rs: (round(st.mean([r[key] for r in xs if r.get(key) is not None]), 3)
                               if any(r.get(key) is not None for r in xs) else None)
    rep["rules"][v] = {
        "success": f"{k}/{n}", "success_rate": round(k / n, 3), "wilson95": [round(x, 3) for x in wilson(k, n)],
        "false_stops": sum(bool(r["false_stop"]) for r in rs), "misses": sum(bool(r["miss"]) for r in rs),
        "spl": round(st.mean(spl), 3) if spl else None,
        "competitive_ratio": round(st.mean(ratios), 3) if ratios else None,
        "competitive_ratio_n": f"{len(ratios)} of {len(succ)} successes",
        "gpu_mem_peak_gb_max": max(r["gpu_mem_peak_gb"] for r in rs),
        "first_seen_step": mean("first_seen_step"), "seen_at_all": f"{sum(r['first_seen_step'] is not None for r in rs)}/{n}",
        "clip_top1_on_target_rate": mean("clip_top1_on_target_rate"), "llava_accuracy": mean("llava_accuracy"),
        "failure_kinds": {kd: sum(kind(r) == kd for r in rs) for kd in KINDS},
    }
if set(rules) == {"paper", "ours"}:
    by = {(r["variant"], r["task"], str(r["seed"])): r for r in rows}
    pairs = [(f"{t}|{cl.get(s, s)}", by[("ours", t, s)]["success"], by[("paper", t, s)]["success"])
             for (v, t, s) in by if v == "ours" and ("paper", t, s) in by]
    rep["ours_minus_paper"] = paired(pairs, rng)

rep["per_target"] = {}
for t in sorted({r["task"] for r in rows}):
    rep["per_target"][t] = {v: "".join("✓" if r["success"] else ("✗" if r["false_stop"] else "·")
                                       for r in sorted([r for r in rows if r["variant"] == v and r["task"] == t],
                                                       key=lambda r: r["seed"])) for v in rules}
rep["failures"] = [{"episode": r["episode"].replace(args.scene + "_", ""), "kind": kind(r),
                    "end_m": r["end_dist_to_target_m"], "reason": r["end_reason"], "beside": beside(r["end_position"])}
                   for r in rows if not r["success"]]
json.dump(rep, open(os.path.join(args.folder, "report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# --- markdown -------------------------------------------------------------------------------------------------
L = [f"# Part 2 Step 1: unchanged port on HM3D {args.scene}", "",
     f"{len(rows)} episodes; start clusters (starts < 1 m apart = one): {len(set(cl.values()))}", "",
     "| | " + " | ".join(NAME[v] for v in rules) + " | source |", "|---|" + "---|" * len(rules) + "---|"]
fmt = {"success": lambda x: f"{x['success']} = {x['success_rate']:.0%} [{x['wilson95'][0]:.0%}–{x['wilson95'][1]:.0%}]",
       "false stops": lambda x: str(x["false_stops"]), "out of steps": lambda x: str(x["misses"]),
       "SPL": lambda x: f"{x['spl']}", "competitive ratio SP/PL": lambda x: f"{x['competitive_ratio']} ({x['competitive_ratio_n']})",
       "peak GPU memory (GB)": lambda x: f"{x['gpu_mem_peak_gb_max']}",
       "target ever in view": lambda x: x["seen_at_all"], "first seen (step)": lambda x: f"{x['first_seen_step']}",
       "CLIP top-1 on target": lambda x: f"{x['clip_top1_on_target_rate']}", "LLaVA accuracy": lambda x: f"{x['llava_accuracy']}"}
src = {"success": "2 m rule, Anderson 2018; Wilson 1927", "false stops": "Part 1", "out of steps": "Part 1",
       "SPL": "Anderson 2018", "competitive ratio SP/PL": f"ATLAS Table 3: {ATLAS_SP_RATIO}",
       "peak GPU memory (GB)": f"ATLAS Table 6, this scene: {ATLAS_GPU_GB_2M} (mapping only)",
       "target ever in view": "Part 1 diagnostic", "first seen (step)": "Part 1 diagnostic",
       "CLIP top-1 on target": "Part 1 diagnostic", "LLaVA accuracy": "Part 1 diagnostic"}
for name, f in fmt.items():
    L.append(f"| {name} | " + " | ".join(f(rep["rules"][v]) for v in rules) + f" | {src[name]} |")
if "ours_minus_paper" in rep:
    d = rep["ours_minus_paper"]
    L += ["", f"Ours − paper: {d['diff']:+.0%} [{d['ci95'][0]:+.0%}, {d['ci95'][1]:+.0%}] (cluster bootstrap, "
              f"{d['clusters']} clusters), only-ours {d['ours_only']} vs only-paper {d['other_only']}, "
              f"exact McNemar p = {d['mcnemar_p']}"]
L += ["", "Per target (by start; ✓ success, ✗ wrong stop, · out of steps):", "",
      "| target | " + " | ".join(NAME[v] for v in rules) + " |", "|---|" + "---|" * len(rules)]
L += [f"| {t} | " + " | ".join(f"`{x[v]}`" for v in rules) + " |" for t, x in rep["per_target"].items()]
L += ["", "Failure kinds:", "", "| kind | " + " | ".join(NAME[v] for v in rules) + " |", "|---|" + "---|" * len(rules)]
L += [f"| {kd} | " + " | ".join(str(rep["rules"][v]["failure_kinds"][kd]) for v in rules) + " |" for kd in KINDS]
L += ["", "Failures (what the robot stopped beside):", ""]
L += [f"- {f['episode']}: {f['kind']}, {f['end_m']} m, {f['reason']}; beside {f['beside']}" for f in rep["failures"]]
open(os.path.join(args.folder, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

# --- figures ---------------------------------------------------------------------------------------------------
fig_per_target(rows, f"HM3D {args.scene[:5]} (the paper's scene)", "part2_step1_per_target.png")

shade = {"success": None, "stopped short (target in view)": 0.55, "wrong object (target not in view)": 0.3,
         "out of steps": 0.12}
fig, ax = plt.subplots(figsize=(9, 2.9))
for i, v in enumerate(rules):
    left = 0
    n = rep["rules"][v]["failure_kinds"]
    tot = sum(n.values())
    for kd in KINDS:
        w = n[kd] / tot
        if not w:
            continue
        alpha = 1.0 if shade[kd] is None else shade[kd]
        ax.barh(i, w, left=left, height=0.58, color=COL[v], alpha=alpha, edgecolor=SURFACE, linewidth=2,
                hatch=None if kd in ("success", "stopped short (target in view)") else ("//" if kd.startswith("wrong") else ".."))
        ax.text(left + w / 2, i, f"{n[kd]}", ha="center", va="center", fontsize=10,
                color=SURFACE if kd == "success" else INK, fontweight="bold")
        left += w
ax.set_yticks(range(len(rules)))
ax.set_yticklabels([NAME[v] for v in rules])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.grid(axis="y", visible=False)
ax.set_title(f"How each episode ended, HM3D {args.scene[:5]} (unchanged agent, {len(rows) // max(1, len(rules))} episodes per rule)",
             loc="left", pad=26)
ax.text(0, 1.02, "solid = success  ·  light = stopped short with the target in view  ·  "
        "// = stopped at a wrong object  ·  dots = out of steps", transform=ax.transAxes, fontsize=8.5, color=INK2)
save(fig, "part2_step1_outcomes.png")
