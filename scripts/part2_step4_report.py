"""Part 2, Step 4 report: LLM decomposition on the 8 abstract tasks (HM3D 00824), against Step 3 and Step 1. CPU only.

  python scripts/part2_step4_report.py -> outputs/part2/step4/report.{json,md},
                                          outputs/plots/part2_step4_{tasks,gain,clip,outcomes}.png

Same starts everywhere (seed + offset 10), so every comparison is paired:
  phrase  (Step 3: paper, ours)          the rule is given "place to rest"
  words   (Step 4: paper+llm, ours+llm)  the same rule is given the LLM's object words
  twin    (Step 1: paper, ours)          the same rule is given the concrete object name (upper reference)
Every number, where it comes from and why it is here:
  success within 2 m of any frozen answer, Wilson   Anderson 2018 / Wilson 1927 (as Steps 1 and 3)
  paired difference, cluster bootstrap, McNemar     Efron & Tibshirani 1993 / McNemar 1947; clusters = task x start
  starts within reach (shortest walk < 0.5 m)       A58: reported separately, a win there says little
  gap closed = (words - phrase) / (twin - phrase)   ours: how much of the cost of abstract wording (Step 3) the
                                                    decomposition recovers, on the tasks that have a twin
  stop beside a proposed non-answer                 ours: a wrong stop next to an object the LLM proposed but Step 2
                                                    did not accept (e.g. "kitchen counter" for a family meal): the
                                                    decomposition's own failure mode, vs CLIP / LLaVA failures
  CLIP relevancy at visible answers                 Part 1 diagnostic; A63 (0.013 for "rest" under ours, Step 3)
  SPL, competitive ratio, peak GPU memory           Anderson 2018; ATLAS Tables 3 (0.59) and 6 (9.68 GB)
"""
import argparse
import json
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from make_plots import COL, INK, INK2, SURFACE, load, plt, save  # noqa: E402
from stats import outcomes, paired, start_clusters, wilson  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--folder", default="outputs/part2/step4")
p.add_argument("--phrase", default="outputs/part2/step3")
p.add_argument("--twins", default="outputs/part2/step1")
p.add_argument("--scene", default="00824-Dd4bFSTQ8gi")
args = p.parse_args()

spec = {t["id"]: t for t in json.load(open(f"data/tasks/{args.scene}_abstract.json"))["tasks"]}
dec = json.load(open(f"data/tasks/{args.scene}_decomposed.json"))["tasks"]
objs = json.load(open(f"data/targets/{args.scene}_objects.json"))
OC = np.array([o["center"][:2] for o in objs])
STRUCTURE = {"wall", "floor", "ceiling", "door frame", "window frame", "beam", "ceiling lamp", "door", "window",
             "unknown", "fire alarm", "ceiling duct", "wall panel", "decoration", "rug", "carpet", "wall lamp",
             "light switch", "outlet", "vent"}
NAME = {"paper": "Paper's rule, phrase", "ours": "Ours, phrase", "paper+llm": "Paper's rule + LLM words",
        "ours+llm": "Ours + LLM words"}
BASE = {"paper+llm": "paper", "ours+llm": "ours"}
COLV = {"paper": COL["paper"], "ours": COL["ours"], "paper+llm": COL["paper"], "ours+llm": COL["ours"]}


def tid_of(r):
    return r.get("task_id") or next(k for k, t in spec.items() if t["task"] == r["task"])


rows = load(args.folder) + load(args.phrase)
for r in rows:
    r["tid"] = tid_of(r)
twin = {(r["variant"], r["task"], int(r["seed"])): r for r in load(args.twins)}
by = {(r["variant"], r["tid"], int(r["seed"])): r for r in rows}
VARS = [v for v in ("paper", "paper+llm", "ours", "ours+llm") if any(r["variant"] == v for r in rows)]
TIDS = list(spec)
cl = start_clusters(outcomes(args.folder))
clu = lambda t, s: f"{t}|{cl.get(str(s), str(s))}"
rng = np.random.default_rng(0)
reach = {(r["tid"], int(r["seed"])) for r in rows if r.get("shortest_path_m") is not None and r["shortest_path_m"] < 0.5}
KINDS = ["success", "stopped short (answer in view)", "stopped beside a proposed non-answer",
         "wrong object (no answer in view)", "out of steps"]


def beside(pos, k=1):
    d = np.linalg.norm(OC - np.asarray(pos[:2]), axis=1)
    return [(objs[i]["category"], round(float(d[i]), 1)) for i in np.argsort(d) if objs[i]["category"] not in STRUCTURE][:k]


def kind(r):
    if r["success"]:
        return "success"
    if not r["false_stop"]:
        return "out of steps"
    if any(r["series"]["vis"][-3:]):
        return "stopped short (answer in view)"
    words = r.get("llm_words") or []
    near = [x for x in beside(r["end_position"], 30) if x[1] < 2.5]   # every object centre within 2.5 m, not just the
    accepted = set(spec[r["tid"]]["answers"])                           # nearest two (a couch centre is farther than a fan's)
    hit = [(c, dd) for c, dd in near if c not in accepted and any(c.split()[-1] == w.split()[-1] for w in words)]   # same head noun: dining chair ~ chair, not towel ~ towel dispenser
    if hit:
        r["proposed_hit"] = hit[0]
        return "stopped beside a proposed non-answer"
    return "wrong object (no answer in view)"


def mean(rs, key):
    xs = [r[key] for r in rs if r.get(key) is not None]
    return round(st.mean(xs), 3) if xs else None


rep = {"scene": args.scene, "within_reach_at_start": sorted(f"{t} s{s}" for t, s in reach), "variants": {}}
for v in VARS:
    rs = [r for r in rows if r["variant"] == v]
    k, n = sum(r["success"] for r in rs), len(rs)
    far = [r for r in rs if (r["tid"], int(r["seed"])) not in reach]
    succ = [r for r in rs if r["success"]]
    rep["variants"][v] = {
        "success": f"{k}/{n}", "rate": round(k / n, 3), "wilson95": [round(x, 3) for x in wilson(k, n)],
        "success_not_within_reach": f"{sum(r['success'] for r in far)}/{len(far)}",
        "false_stops": sum(bool(r["false_stop"]) for r in rs), "misses": sum(bool(r["miss"]) for r in rs),
        "spl": mean(rs, "spl"), "competitive_ratio": mean(succ, "path_ratio"),
        "competitive_ratio_n": f"{sum(r.get('path_ratio') is not None for r in succ)} of {len(succ)}",
        "gpu_mem_peak_gb_max": max(r["gpu_mem_peak_gb"] for r in rs),
        "clip_at_answers": mean(rs, "clip_mean_at_target"), "llava_accuracy": mean(rs, "llava_accuracy"),
        "kinds": {kd: sum(kind(r) == kd for r in rs) for kd in KINDS}}


def pairs_of(a, b, fb=None):
    """(cluster, a ok, b ok) over all (task, start) present for both; fb: how to look up b (default: same rows)"""
    out = []
    for (v, t, s), r in sorted(by.items()):
        if v != a:
            continue
        others = fb(t, s) if fb else [by.get((b, t, s))]
        for o in others:
            if o is not None:
                out.append((clu(t, s), r["success"], o["success"]))
    return out


tw = lambda rule: (lambda t, s: [twin.get((rule, w, s)) for w in spec[t].get("twin", [])])
cmp = {"ours+llm vs ours (phrase)": pairs_of("ours+llm", "ours"),
       "paper+llm vs paper (phrase)": pairs_of("paper+llm", "paper"),
       "ours+llm vs paper+llm": pairs_of("ours+llm", "paper+llm"),
       "ours+llm vs ours on the concrete twin": pairs_of("ours+llm", None, tw("ours")),
       "paper+llm vs paper on the concrete twin": pairs_of("paper+llm", None, tw("paper"))}
rep["paired"] = {k: paired(x, rng) for k, x in cmp.items() if x}

# gap closed on twin tasks: (words - phrase) / (twin - phrase), success rates over the same (task, start, twin) pairs
rep["gap_closed"] = {}
for w, ph in BASE.items():
    a = pairs_of(w, None, tw(ph))
    b = pairs_of(ph, None, tw(ph))
    if a and b:
        words_r, twin_r, phrase_r = np.mean([x for _, x, _ in a]), np.mean([y for _, _, y in a]), np.mean([x for _, x, _ in b])
        rep["gap_closed"][w] = {"phrase": round(phrase_r, 3), "words": round(words_r, 3), "twin": round(twin_r, 3),
                                "fraction": round((words_r - phrase_r) / (twin_r - phrase_r), 2) if twin_r > phrase_r else None}  # no gap to close when the twin is not better

sym = lambda r: "✓" if r["success"] else ("✗" if r["false_stop"] else "·")
rep["per_task"] = {}
for t in TIDS:
    x = {"task": spec[t]["task"], "words": dec[t]["words"]}
    for v in VARS:
        rs = sorted([r for r in rows if r["variant"] == v and r["tid"] == t], key=lambda r: r["seed"])
        x[v] = "".join(sym(r) for r in rs)
        x[v + "_clip"] = mean(rs, "clip_mean_at_target")
        x[v + "_reached"] = [r.get("nearest_answer", [None])[0] for r in rs if r["success"]]
    for rule in ("paper", "ours"):
        x[rule + "_twin"] = {w: "".join(sym(twin[(rule, w, s)]) if (rule, w, s) in twin else "?" for s in (0, 1, 2))
                             for w in spec[t].get("twin", [])}
    rep["per_task"][t] = x
rep["failures"] = [{"episode": f"{r['tid']} s{r['seed']} {r['variant']}", "kind": kind(r), "end_m": r["end_dist_to_target_m"],
                    "beside": r.get("proposed_hit") and [r["proposed_hit"]] or beside(r["end_position"], 2), "reason": r["end_reason"]}
                   for r in rows if r["variant"] in BASE and not r["success"]]
json.dump(rep, open(os.path.join(args.folder, "report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# --- markdown ---------------------------------------------------------------------------------------------------------
L = [f"# Part 2 Step 4: LLM decomposition on 8 abstract tasks, HM3D {args.scene}", "",
     "Same 3 starts as Steps 1 and 3. Phrase = Step 3; LLM words = Step 4.", "",
     "| | " + " | ".join(NAME[v] for v in VARS) + " | source |", "|---|" + "---|" * len(VARS) + "---|"]
fmt = {"success": lambda x: f"{x['success']} = {x['rate']:.0%} [{x['wilson95'][0]:.0%}–{x['wilson95'][1]:.0%}]",
       "success, starts not within reach": lambda x: x["success_not_within_reach"],
       "wrong stops / out of steps": lambda x: f"{x['false_stops']} / {x['misses']}", "SPL": lambda x: str(x["spl"]),
       "competitive ratio SP/PL": lambda x: f"{x['competitive_ratio']} ({x['competitive_ratio_n']})",
       "CLIP at visible answers": lambda x: str(x["clip_at_answers"]), "LLaVA accuracy": lambda x: str(x["llava_accuracy"]),
       "peak GPU memory (GB)": lambda x: str(x["gpu_mem_peak_gb_max"])}
src = {"success": "2 m, Anderson 2018; Wilson 1927", "success, starts not within reach": "A58",
       "wrong stops / out of steps": "Part 1", "SPL": "Anderson 2018", "competitive ratio SP/PL": "ATLAS Table 3: 0.59",
       "CLIP at visible answers": "Part 1 diagnostic; A63", "LLaVA accuracy": "Part 1 diagnostic",
       "peak GPU memory (GB)": "ATLAS Table 6: 9.68 (mapping only)"}
L += [f"| {k} | " + " | ".join(f(rep["variants"][v]) for v in VARS) + f" | {src[k]} |" for k, f in fmt.items()]
L += ["", "Paired comparisons (clusters = task × start; 'first only' = episodes only the first one got right):", ""]
for k, d in rep["paired"].items():
    L.append(f"- {k}: {d['diff']:+.0%} [{d['ci95'][0]:+.0%}, {d['ci95'][1]:+.0%}], first only {d['ours_only']}, "
             f"second only {d['other_only']}, McNemar p = {d['mcnemar_p']} ({d['n_pairs']} pairs)")
L += ["", "Gap closed on tasks with a concrete twin, (words − phrase) / (twin − phrase):", ""]
L += [f"- {NAME[w]}: phrase {g['phrase']:.0%} → words {g['words']:.0%}; concrete twin {g['twin']:.0%}; "
      f"fraction closed {g['fraction']}" for w, g in rep["gap_closed"].items()]
L += ["", "Per task (by start; ✓ success, ✗ wrong stop, · out of steps):", "",
      "| task | LLM words | " + " | ".join(NAME[v] for v in VARS) + " | twin (ours) |", "|---|---|" + "---|" * len(VARS) + "---|"]
for t, x in rep["per_task"].items():
    L.append(f"| {x['task']} | {', '.join(x['words'])} | " + " | ".join(f"`{x[v]}`" for v in VARS)
             + f" | {' '.join(f'{w} `{s}`' for w, s in x['ours_twin'].items()) or '–'} |")
L += ["", "How episodes ended:", "", "| | " + " | ".join(NAME[v] for v in VARS) + " |", "|---|" + "---|" * len(VARS)]
L += [f"| {kd} | " + " | ".join(str(rep["variants"][v]["kinds"][kd]) for v in VARS) + " |" for kd in KINDS]
L += ["", f"Starts within reach of an answer: {', '.join(rep['within_reach_at_start'])}", "", "Failures with LLM words:", ""]
L += [f"- {f['episode']}: {f['kind']}, {f['end_m']} m; beside {f['beside']}; {f['reason']}" for f in rep["failures"]]
open(os.path.join(args.folder, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

# --- figure 1: per task, phrase vs words (both rules) + concrete twin of ours --------------------------------------------
fig, ax = plt.subplots(figsize=(11, 4.4))
x0, w = np.arange(len(TIDS)), 0.19
for i, v in enumerate(VARS):
    vals = [np.mean([r["success"] for r in rows if r["variant"] == v and r["tid"] == t] or [np.nan]) for t in TIDS]
    ax.bar(x0 + (i - 1.5) * w, vals, w, color=COLV[v], alpha=1.0 if "+llm" in v else 0.35, edgecolor=SURFACE,
           linewidth=1.5, label=NAME[v])
tw_ours = [np.mean([twin[("ours", c, s)]["success"] for c in spec[t].get("twin", []) for s in (0, 1, 2)
                    if ("ours", c, s) in twin] or [np.nan]) for t in TIDS]
ax.scatter(x0 + 1.5 * w, tw_ours, marker="_", s=260, linewidths=2.5, color=INK, zorder=5,
           label="Ours on the concrete word (Step 1)")
ax.set_xticks(x0)
ax.set_xticklabels([spec[t]["task"].replace("place to ", "…") for t in TIDS], rotation=18, ha="right", fontsize=9)
ax.set_ylim(0, 1.08)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_ylabel("success (3 starts)")
ax.set_title("Given the LLM's object words instead of the phrase (HM3D 00824, same starts)", loc="left", pad=22)
ax.text(0, 1.02, "light = given the phrase (Step 3)  ·  solid = given the LLM words (Step 4)  ·  black tick = ours on "
        "the concrete word (Step 1)", transform=ax.transAxes, fontsize=8.5, color=INK2)
ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.28))
ax.grid(axis="x", visible=False)
save(fig, "part2_step4_tasks.png")

# --- figure 2: success with intervals, the four variants + concrete twin, all and not-within-reach ------------------
fig, ax = plt.subplots(figsize=(8.5, 3.6))
labels, vals, los, his, cols, alph = [], [], [], [], [], []
for v in VARS:
    x = rep["variants"][v]
    k, n = map(int, x["success"].split("/"))
    lo, hi = wilson(k, n)
    labels.append(NAME[v]); vals.append(k / n); los.append(k / n - lo); his.append(hi - k / n)
    cols.append(COLV[v]); alph.append(1.0 if "+llm" in v else 0.35)
for i in range(len(VARS)):
    ax.barh(i, vals[i], color=cols[i], alpha=alph[i], height=0.6, edgecolor=SURFACE)
    ax.errorbar(vals[i], i, xerr=[[los[i]], [his[i]]], color=INK, capsize=3, lw=1)
    ax.text(min(vals[i] + his[i] + 0.02, 0.9), i, f"{vals[i]:.0%}  ({rep['variants'][VARS[i]]['success_not_within_reach']} "
            "away from an answer)", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(VARS)))
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.set_title("Abstract-task success, 24 episodes each, 95% Wilson intervals", loc="left")
ax.grid(axis="y", visible=False)
save(fig, "part2_step4_gain.png")

# --- figure 3: CLIP at the visible answers, phrase vs words, ours --------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 3.6))
for i, v in enumerate([v for v in ("ours", "ours+llm") if v in VARS]):
    vals = [rep["per_task"][t][v + "_clip"] for t in TIDS]
    ax.bar(x0 + (i - 0.5) * 0.36, [np.nan if a is None else a for a in vals], 0.36, color=COLV[v],
           alpha=1.0 if "+llm" in v else 0.35, edgecolor=SURFACE, linewidth=1.5, label=NAME[v])
ax.set_xticks(x0)
ax.set_xticklabels([spec[t]["task"].replace("place to ", "…") for t in TIDS], rotation=18, ha="right", fontsize=9)
ax.set_ylim(0, 1)
ax.set_ylabel("mean CLIP relevancy\non visible answers")
ax.set_title("Ours: CLIP on the right answers, given the phrase vs the LLM words (A63)", loc="left")
ax.legend(fontsize=8.5, frameon=False)
ax.grid(axis="x", visible=False)
save(fig, "part2_step4_clip.png")

# --- figure 4: how episodes ended ------------------------------------------------------------------------------------------
shade = dict(zip(KINDS, [1.0, 0.6, 0.45, 0.3, 0.12]))
hatch = dict(zip(KINDS, [None, None, "xx", "//", ".."]))
fig, ax = plt.subplots(figsize=(9.5, 3.4))
for i, v in enumerate(VARS):
    left, n = 0, rep["variants"][v]["kinds"]
    tot = sum(n.values())
    for kd in KINDS:
        wd = n[kd] / tot
        if wd:
            ax.barh(i, wd, left=left, height=0.6, color=COLV[v], alpha=shade[kd], hatch=hatch[kd], edgecolor=SURFACE,
                    linewidth=1.5)
            ax.text(left + wd / 2, i, str(n[kd]), ha="center", va="center", fontsize=9, fontweight="bold",
                    color=SURFACE if kd == "success" else INK)
            left += wd
ax.set_yticks(range(len(VARS)))
ax.set_yticklabels([NAME[v] for v in VARS])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
ax.grid(axis="y", visible=False)
ax.set_title("How abstract-task episodes ended", loc="left", pad=26)
ax.text(0, 1.02, "solid = success · light = stopped short, answer in view · xx = beside an object the LLM proposed "
        "but is not an answer · // = other wrong stop · dots = out of steps", transform=ax.transAxes, fontsize=7.5, color=INK2)
save(fig, "part2_step4_outcomes.png")
