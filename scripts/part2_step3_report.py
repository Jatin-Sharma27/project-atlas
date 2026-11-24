"""Part 2, Step 3 report: the UNCHANGED agent on the 8 abstract tasks frozen in Step 2 (HM3D 00824). CPU only.

  python scripts/part2_step3_report.py [--folder outputs/part2/step3] [--twins outputs/part2/step1]
    -> <folder>/report.json, <folder>/report.md, outputs/plots/part2_step3_{tasks,outcomes,clip}.png

Every number, where it comes from and why it is here:
  success (end within 2 m of ANY accepted answer)  Anderson et al. 2018, with the answer set fixed by object id in
                                                   Step 2 (data/tasks/<scene>_abstract.json) before any run
  which answer was reached                         ours: an abstract task has several right answers; which one the
                                                   robot picks shows how it read the task
  Wilson 95% interval; cluster bootstrap; McNemar  Wilson 1927; Efron & Tibshirani 1993; McNemar 1947 (as Step 1)
  abstract vs concrete twin, same start            ours: the paper says abstract tasks are harder (Sec. VI.C) but never
                                                   measures it; this pairs each abstract episode with the Step 1
                                                   episode of its concrete twin from the same start and rule, so the
                                                   drop is the cost of the wording alone. "place to rest" has two twins
                                                   (sofa, bed) and enters once per twin; the bootstrap resamples starts
  SPL, competitive ratio SP/PL                     Anderson 2018; ATLAS Table 3 (0.59)
  failure kind (stopped short / wrong object /     ours, Part 1 + Step 1: different failures need different fixes
  out of steps)
  CLIP at the answers (mean relevancy on visible   Part 1 diagnostic, used here to test Step 2's written prediction 1:
  answers; top-1 pixel on an answer)               the contrastive confuser list (sofa, bed, table, ...) should darken
                                                   the right answers for "place to rest"
  starts within reach (shortest walk < 0.5 m)      A58: such wins say little; flagged, SPL undefined for them
"""
import argparse
import json
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from make_plots import COL, INK, INK2, NAME, SURFACE, load, plt, save  # noqa: E402
from stats import outcomes, paired, start_clusters, wilson  # noqa: E402

ATLAS_SP_RATIO = 0.59
p = argparse.ArgumentParser()
p.add_argument("--folder", default="outputs/part2/step3")
p.add_argument("--twins", default="outputs/part2/step1")
p.add_argument("--scene", default="00824-Dd4bFSTQ8gi")
args = p.parse_args()

spec = {t["id"]: t for t in json.load(open(f"data/tasks/{args.scene}_abstract.json"))["tasks"]}
rows = load(args.folder)
for r in rows:
    r["tid"] = r.get("task_id") or next(k for k, t in spec.items() if t["task"] == r["task"])
twin_rows = load(args.twins) if os.path.isdir(args.twins) else []
TWIN = {(r["variant"], r["task"], int(r["seed"])): r for r in twin_rows}
rules = [v for v in ("paper", "ours") if any(r["variant"] == v for r in rows)]
TIDS = [t for t in spec if any(r["tid"] == t for r in rows)]
rng = np.random.default_rng(0)
KINDS = ["success", "stopped short (target in view)", "wrong object (target not in view)", "out of steps"]


def kind(r):
    if r["success"]:
        return "success"
    if not r["false_stop"]:
        return "out of steps"
    return "stopped short (target in view)" if any(r["series"]["vis"][-3:]) else "wrong object (target not in view)"


def mean(rs, key):
    xs = [r[key] for r in rs if r.get(key) is not None]
    return round(st.mean(xs), 3) if xs else None


oc = outcomes(args.folder)
cl = start_clusters(oc)
clu = lambda s: cl.get(str(s), str(s))
rep = {"scene": args.scene, "episodes": len(rows), "start_clusters": len(set(cl.values())), "rules": {}}
for v in rules:
    rs = [r for r in rows if r["variant"] == v]
    k, n = sum(r["success"] for r in rs), len(rs)
    succ = [r for r in rs if r["success"]]
    rep["rules"][v] = {
        "success": f"{k}/{n}", "success_rate": round(k / n, 3), "wilson95": [round(x, 3) for x in wilson(k, n)],
        "false_stops": sum(bool(r["false_stop"]) for r in rs), "misses": sum(bool(r["miss"]) for r in rs),
        "spl": mean(rs, "spl"), "competitive_ratio": mean(succ, "path_ratio"),
        "competitive_ratio_n": f"{sum(r.get('path_ratio') is not None for r in succ)} of {len(succ)} successes",
        "gpu_mem_peak_gb_max": max(r["gpu_mem_peak_gb"] for r in rs),
        "seen_at_all": f"{sum(r['first_seen_step'] is not None for r in rs)}/{n}",
        "clip_top1_on_target_rate": mean(rs, "clip_top1_on_target_rate"), "llava_accuracy": mean(rs, "llava_accuracy"),
        "failure_kinds": {kd: sum(kind(r) == kd for r in rs) for kd in KINDS}}

by = {(r["variant"], r["tid"], int(r["seed"])): r for r in rows}
if set(rules) == {"paper", "ours"}:
    rep["ours_minus_paper"] = paired([(f"{t}|{clu(s)}", by[("ours", t, s)]["success"], by[("paper", t, s)]["success"])
                                      for (v, t, s) in by if v == "ours" and ("paper", t, s) in by], rng)

# --- abstract vs concrete twin, same start and rule -------------------------------------------------------------
rep["abstract_vs_concrete"] = {}
for v in rules:
    pairs, rows_t = [], []
    for (vv, t, s), r in sorted(by.items()):
        if vv != v:
            continue
        for tw in spec[t].get("twin", []):
            c = TWIN.get((v, tw, s))
            if c is not None:
                pairs.append((f"{t}|{clu(s)}", r["success"], c["success"]))
                rows_t.append(f"{t}~{tw} s{s}: abstract {'✓' if r['success'] else '✗'} concrete {'✓' if c['success'] else '✗'}")
    if pairs:
        d = paired(pairs, rng)       # "ours_only" here = abstract only, "other_only" = concrete only
        d.update(abstract_rate=round(np.mean([a for _, a, _ in pairs]), 3),
                 concrete_rate=round(np.mean([c for _, _, c in pairs]), 3), pairs_list=rows_t)
        rep["abstract_vs_concrete"][v] = d

# --- per task -------------------------------------------------------------------------------------------------------
sym = lambda r: "✓" if r["success"] else ("✗" if r["false_stop"] else "·")
rep["per_task"] = {}
for t in TIDS:
    x = {"task": spec[t]["task"], "twin": spec[t].get("twin", [])}
    for v in rules:
        rs = sorted([r for r in rows if r["variant"] == v and r["tid"] == t], key=lambda r: r["seed"])
        x[v] = "".join(sym(r) for r in rs)
        x[v + "_twin"] = {tw: "".join(sym(TWIN[(v, tw, int(r["seed"]))]) if (v, tw, int(r["seed"])) in TWIN else "?"
                               for r in rs) for tw in x["twin"]}
        x[v + "_reached"] = [r.get("nearest_answer", [None])[0] for r in rs if r["success"]]
        x[v + "_clip_at_answer"] = mean(rs, "clip_mean_at_target")
        x[v + "_clip_top1"] = mean(rs, "clip_top1_on_target_rate")
    rep["per_task"][t] = x

# Step 2 prediction 1: confusers darken the answers. CLIP at the answers, abstract vs the concrete twins, per rule.
rep["clip_prediction1"] = {}
for v in rules:
    ab = [r for r in rows if r["variant"] == v and r["tid"] == "rest"]
    co = [r for r in twin_rows if r["variant"] == v and r["task"] in ("sofa", "bed")]
    rep["clip_prediction1"][v] = {"rest_clip_at_answer": mean(ab, "clip_mean_at_target"),
                                  "sofa_bed_clip_at_target": mean(co, "clip_mean_at_target"),
                                  "rest_top1_on_answer": mean(ab, "clip_top1_on_target_rate"),
                                  "sofa_bed_top1_on_target": mean(co, "clip_top1_on_target_rate")}

rep["within_reach_at_start"] = sorted({f"{r['tid']} s{r['seed']} ({r['shortest_path_m']} m)" for r in rows
                                       if r.get("shortest_path_m") is not None and r["shortest_path_m"] < 0.5})
rep["failures"] = [{"episode": f"{r['tid']} s{r['seed']} {r['variant']}", "kind": kind(r),
                    "end_m": r["end_dist_to_target_m"], "reason": r["end_reason"],
                    "nearest_answer": r.get("nearest_answer")} for r in rows if not r["success"]]
json.dump(rep, open(os.path.join(args.folder, "report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# --- markdown -------------------------------------------------------------------------------------------------------
L = [f"# Part 2 Step 3: unchanged agent on 8 abstract tasks, HM3D {args.scene}", "",
     f"{len(rows)} episodes; {rep['start_clusters']} distinct starts", "",
     "| | " + " | ".join(NAME[v] for v in rules) + " | source |", "|---|" + "---|" * len(rules) + "---|"]
fmt = {"success": lambda x: f"{x['success']} = {x['success_rate']:.0%} [{x['wilson95'][0]:.0%}–{x['wilson95'][1]:.0%}]",
       "false stops": lambda x: str(x["false_stops"]), "out of steps": lambda x: str(x["misses"]),
       "SPL": lambda x: str(x["spl"]), "competitive ratio SP/PL": lambda x: f"{x['competitive_ratio']} ({x['competitive_ratio_n']})",
       "peak GPU memory (GB)": lambda x: str(x["gpu_mem_peak_gb_max"]), "answer ever in view": lambda x: x["seen_at_all"],
       "CLIP top-1 on an answer": lambda x: str(x["clip_top1_on_target_rate"]), "LLaVA accuracy": lambda x: str(x["llava_accuracy"])}
src = {"success": "2 m to any frozen answer; Wilson 1927", "false stops": "Part 1", "out of steps": "Part 1",
       "SPL": "Anderson 2018", "competitive ratio SP/PL": f"ATLAS Table 3: {ATLAS_SP_RATIO}",
       "peak GPU memory (GB)": "ATLAS Table 6: 9.68 (mapping only)", "answer ever in view": "Part 1 diagnostic",
       "CLIP top-1 on an answer": "Part 1 diagnostic", "LLaVA accuracy": "Part 1 diagnostic"}
L += [f"| {k} | " + " | ".join(f(rep["rules"][v]) for v in rules) + f" | {src[k]} |" for k, f in fmt.items()]
if "ours_minus_paper" in rep:
    d = rep["ours_minus_paper"]
    L += ["", f"Ours − paper: {d['diff']:+.0%} [{d['ci95'][0]:+.0%}, {d['ci95'][1]:+.0%}], only-ours {d['ours_only']} "
              f"vs only-paper {d['other_only']}, exact McNemar p = {d['mcnemar_p']} ({d['clusters']} clusters)"]
L += ["", "Abstract vs concrete twin (same start, same rule; Step 1 episodes):", ""]
for v, d in rep["abstract_vs_concrete"].items():
    L.append(f"- {NAME[v]}: abstract {d['abstract_rate']:.0%} vs concrete {d['concrete_rate']:.0%}, difference "
             f"{d['diff']:+.0%} [{d['ci95'][0]:+.0%}, {d['ci95'][1]:+.0%}]; only abstract {d['ours_only']}, only concrete "
             f"{d['other_only']}, McNemar p = {d['mcnemar_p']} ({d['n_pairs']} pairs)")
L += ["", "Per task (by start; ✓ success, ✗ wrong stop, · out of steps; twin = Step 1 concrete task, same starts):", "",
      "| task | " + " | ".join(f"{NAME[v]} | twin" for v in rules) + " | answers reached (ours) |",
      "|---|" + "---|---|" * len(rules) + "---|"]
for t, x in rep["per_task"].items():
    cells = []
    for v in rules:
        cells += [f"`{x[v]}`", " ".join(f"{tw} `{s}`" for tw, s in x[v + "_twin"].items()) or "–"]
    L.append(f"| {x['task']} | " + " | ".join(cells) + f" | {', '.join(a for a in x.get('ours_reached', []) if a) or '–'} |")
L += ["", "Failure kinds:", "", "| kind | " + " | ".join(NAME[v] for v in rules) + " |", "|---|" + "---|" * len(rules)]
L += [f"| {kd} | " + " | ".join(str(rep["rules"][v]["failure_kinds"][kd]) for v in rules) + " |" for kd in KINDS]
L += ["", "Step 2 prediction 1 (confusers darken the answers of 'place to rest'): CLIP relevancy at visible answers",
      "", "| rule | 'place to rest' | sofa + bed (Step 1) | top-1 on answer: rest | sofa + bed |", "|---|---|---|---|---|"]
L += [f"| {NAME[v]} | {x['rest_clip_at_answer']} | {x['sofa_bed_clip_at_target']} | {x['rest_top1_on_answer']} | "
      f"{x['sofa_bed_top1_on_target']} |" for v, x in rep["clip_prediction1"].items()]
L += ["", f"Starts within reach of an answer (SPL undefined, A58): {', '.join(rep['within_reach_at_start']) or 'none'}",
      "", "Failures:", ""]
L += [f"- {f['episode']}: {f['kind']}, {f['end_m']} m, {f['reason']}; nearest answer {f['nearest_answer']}"
      for f in rep["failures"]]
open(os.path.join(args.folder, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

# --- figure 1: per task, abstract vs concrete twin, both rules --------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.2))
x0 = np.arange(len(TIDS))
w = 0.2
for i, v in enumerate(rules):
    ab = [np.mean([r["success"] for r in rows if r["variant"] == v and r["tid"] == t]) for t in TIDS]
    tw = []
    for t in TIDS:
        cs = [TWIN[(v, c, int(r["seed"]))]["success"] for r in rows if r["variant"] == v and r["tid"] == t
              for c in spec[t].get("twin", []) if (v, c, int(r["seed"])) in TWIN]
        tw.append(np.mean(cs) if cs else np.nan)
    off = (i - 0.5) * 2 * w
    ax.bar(x0 + off - w / 2, ab, w, color=COL[v], edgecolor=SURFACE, linewidth=2, label=f"{NAME[v]}: abstract task")
    ax.bar(x0 + off + w / 2, np.nan_to_num(tw), w, color=COL[v], alpha=0.35, edgecolor=SURFACE, linewidth=2,
           label=f"{NAME[v]}: concrete twin (Step 1)")
ax.set_xticks(x0)
ax.set_xticklabels([spec[t]["task"].replace("place to ", "…") for t in TIDS], rotation=18, ha="right", fontsize=9)
ax.set_ylim(0, 1.05)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_ylabel("success (3 starts)")
ax.set_title("Abstract task vs its concrete twin, same starts (HM3D 00824, unchanged agent)", loc="left", pad=22)
ax.text(0, 1.02, "every task reads \"place to …\"; light bars = the concrete word from Step 1 (no bar = no twin)",
        transform=ax.transAxes, fontsize=8.5, color=INK2)
ax.legend(ncol=2, fontsize=8.5, frameon=False, loc="upper right")
ax.grid(axis="x", visible=False)
save(fig, "part2_step3_tasks.png")

# --- figure 2: how episodes ended ------------------------------------------------------------------------------------
shade = {"success": 1.0, "stopped short (target in view)": 0.55, "wrong object (target not in view)": 0.3, "out of steps": 0.12}
fig, ax = plt.subplots(figsize=(9, 2.9))
for i, v in enumerate(rules):
    left, n = 0, rep["rules"][v]["failure_kinds"]
    tot = sum(n.values())
    for kd in KINDS:
        wd = n[kd] / tot
        if not wd:
            continue
        ax.barh(i, wd, left=left, height=0.58, color=COL[v], alpha=shade[kd], edgecolor=SURFACE, linewidth=2,
                hatch=None if kd in KINDS[:2] else ("//" if kd.startswith("wrong") else ".."))
        ax.text(left + wd / 2, i, str(n[kd]), ha="center", va="center", fontsize=10, fontweight="bold",
                color=SURFACE if kd == "success" else INK)
        left += wd
ax.set_yticks(range(len(rules)))
ax.set_yticklabels([NAME[v] for v in rules])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.grid(axis="y", visible=False)
ax.set_title(f"How each abstract-task episode ended (HM3D 00824, {len(rows) // max(1, len(rules))} per rule)", loc="left", pad=26)
ax.text(0, 1.02, "solid = success  ·  light = stopped short with an answer in view  ·  // = stopped at a non-answer  ·  "
        "dots = out of steps", transform=ax.transAxes, fontsize=8.5, color=INK2)
save(fig, "part2_step3_outcomes.png")

# --- figure 3: CLIP relevancy at the visible answers, per task ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 3.6))
for i, v in enumerate(rules):
    vals = [rep["per_task"][t][v + "_clip_at_answer"] for t in TIDS]
    ax.bar(x0 + (i - 0.5) * 0.36, [np.nan if a is None else a for a in vals], 0.36, color=COL[v], edgecolor=SURFACE,
           linewidth=2, label=NAME[v] + (" (contrastive CLIP)" if v == "ours" else " (plain CLIP)"))
ax.set_xticks(x0)
ax.set_xticklabels([spec[t]["task"].replace("place to ", "…") for t in TIDS], rotation=18, ha="right", fontsize=9)
ax.set_ylim(0, 1)
ax.set_ylabel("mean CLIP relevancy\non visible answers")
ax.set_title("Does CLIP light up the right answers? (Step 2 prediction 1: dark for \"rest\" under ours)", loc="left")
ax.legend(fontsize=8.5, frameon=False)
ax.grid(axis="x", visible=False)
save(fig, "part2_step3_clip.png")
