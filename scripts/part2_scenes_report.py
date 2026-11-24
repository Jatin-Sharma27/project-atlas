"""Part 2, more scenes (option 1): does "LLM words + our stop rule" hold in houses it was not developed on? CPU only.

  python scripts/part2_scenes_report.py -> outputs/part2/scenes/report.{json,md},
                                           outputs/plots/part2_scenes_{houses,tasks,outcomes,effects,clip}.png

Houses: the 7 single-floor HM3D val scenes chosen by a fixed rule (docs/rounds.md, "More scenes"), answers frozen per
scene before any run. 00824 (where the method was built, Steps 3-4) is shown beside them but kept OUT of the headline,
because the confuser rule and the decision to use words were made looking at it.
Variants (same starts, seed + offset 10): paper = ATLAS's rule given the phrase; ours = Part 1 rule given the phrase;
ours+llm = Part 1 rule given the 7B LLM's object words (Step 4 file, LLM saw only the phrase).

Every number, where it comes from and why it is here:
  success within 2 m of any frozen answer, Wilson 95%   Anderson 2018 / Wilson 1927 (as every Part 2 step)
  paired difference, bootstrap over HOUSES, McNemar     Efron & Tibshirani 1993 / McNemar 1947. Resampling whole houses
                                                        is the honest interval for "does it hold in other houses": one
                                                        easy house cannot carry it. (task x start clusters also given)
  starts within reach (shortest walk < 0.5 m)           A58: none here (checked before the run)
  SPL; competitive ratio SP/PL                          Anderson 2018; ATLAS Table 3 (0.59)
  CLIP relevancy at visible answers                     Part 1 diagnostic; A63 (the confuser blind spot)
  LLaVA accuracy (answer matches ground truth)          Part 1 diagnostic
  stop beside a proposed non-answer                     Step 4 (A64): the LLM's own failure mode
  peak GPU memory                                       ATLAS Table 6: 9.68 GB (mapping only)
"""
import argparse
import json
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from make_plots import COL, INK, INK2, SURFACE, load, plt, save  # noqa: E402
from stats import paired, wilson  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--root", default="outputs/part2/scenes")
p.add_argument("--scenes", nargs="+", default=["00813-svBbv1Pavdk", "00827-BAbdmeyTvMZ", "00848-ziup5kvtCCR",
                                               "00853-5cdEh9F2hJL", "00871-VBzV5z6i1WS", "00876-mv2HUxq3B53",
                                               "00880-Nfvxx8J5NCo"])
p.add_argument("--dev", default="00824-Dd4bFSTQ8gi", help="development house (Steps 3-4), shown separately")
args = p.parse_args()

VARS = ["paper", "ours", "ours+llm"]
NAME = {"paper": "Paper's rule, phrase", "ours": "Ours, phrase", "ours+llm": "Ours + LLM words"}
COLV = {"paper": COL["paper"], "ours": "#9cc3ef", "ours+llm": COL["ours"]}
TIDS = ["rest", "wash", "cold", "meal", "toilet", "cook", "work", "warm"]
STRUCTURE = {"wall", "floor", "ceiling", "door frame", "window frame", "beam", "ceiling lamp", "door", "window",
             "unknown", "fire alarm", "ceiling duct", "wall panel", "decoration", "rug", "carpet", "wall lamp",
             "light switch", "outlet", "vent"}
KINDS = ["success", "stopped short (answer in view)", "stopped beside a proposed non-answer",
         "wrong object (no answer in view)", "out of steps"]
WORDS = {x["task"]: x["words"] for x in json.load(open(f"data/tasks/{args.dev}_decomposed.json"))["tasks"].values()}


def scene_rows(scene, folders):
    spec = {t["id"]: t for t in json.load(open(f"data/tasks/{scene}_abstract.json"))["tasks"]}
    objs = json.load(open(f"data/targets/{scene}_objects.json"))
    oc = np.array([o["center"][:2] for o in objs])
    out = []
    for f in folders:
        for r in load(f):
            if r["variant"] not in VARS:
                continue
            r["tid"] = r.get("task_id") or next(k for k, t in spec.items() if t["task"] == r["task"])
            r["house"] = scene[:5]
            r["kind"] = kind(r, spec, objs, oc)
            out.append(r)
    return out


def kind(r, spec, objs, oc):
    if r["success"]:
        return "success"
    if not r["false_stop"]:
        return "out of steps"
    if any(r["series"]["vis"][-3:]):
        return "stopped short (answer in view)"
    d = np.linalg.norm(oc - np.asarray(r["end_position"][:2]), axis=1)
    near = [(objs[i]["category"], d[i]) for i in np.argsort(d)[:40] if d[i] < 2.5 and objs[i]["category"] not in STRUCTURE]
    accepted = set(spec[r["tid"]]["answers"])
    words = WORDS.get(r["task"], [])                    # the LLM's words for this phrase (same in every house)
    hit = [(c, round(float(x), 1)) for c, x in near
           if c not in accepted and any(c.split()[-1] == w.split()[-1] for w in words)]
    if hit:
        r["proposed_hit"] = hit[0]
        return "stopped beside a proposed non-answer"
    return "wrong object (no answer in view)"


def mean(rs, key):
    xs = [r[key] for r in rs if r.get(key) is not None]
    return round(st.mean(xs), 3) if xs else None


def summary(rs):
    k, n = sum(r["success"] for r in rs), len(rs)
    succ = [r for r in rs if r["success"]]
    return {"success": f"{k}/{n}", "rate": round(k / n, 3) if n else None,
            "wilson95": [round(x, 3) for x in wilson(k, n)] if n else None,
            "false_stops": sum(bool(r["false_stop"]) for r in rs), "misses": sum(bool(r["miss"]) for r in rs),
            "spl": mean(rs, "spl"), "competitive_ratio": mean(succ, "path_ratio"),
            "clip_at_answers": mean(rs, "clip_mean_at_target"), "llava_accuracy": mean(rs, "llava_accuracy"),
            "path_m": mean(rs, "path_length_m"), "gpu_mem_peak_gb_max": max((r["gpu_mem_peak_gb"] for r in rs), default=None),
            "kinds": {kd: sum(r["kind"] == kd for r in rs) for kd in KINDS}}


rows = []
for s in args.scenes:
    rows += scene_rows(s, [os.path.join(args.root, s)])
dev = scene_rows(args.dev, ["outputs/part2/step3", "outputs/part2/step4"])
HOUSES = [s[:5] for s in args.scenes if any(r["house"] == s[:5] for r in rows)]
by = {(r["house"], r["variant"], r["tid"], int(r["seed"])): r for r in rows}
rng = np.random.default_rng(0)

rep = {"houses": HOUSES, "dev_house": args.dev[:5], "episodes": len(rows),
       "within_reach_at_start": sorted({f"{r['house']} {r['tid']} s{r['seed']}" for r in rows
                                        if r.get("shortest_path_m") is not None and r["shortest_path_m"] < 0.5}),
       "variants": {v: summary([r for r in rows if r["variant"] == v]) for v in VARS},
       "dev_variants": {v: summary([r for r in dev if r["variant"] == v]) for v in VARS},
       "per_house": {h: {v: summary([r for r in rows if r["house"] == h and r["variant"] == v]) for v in VARS}
                     for h in HOUSES},
       "per_task": {t: {v: summary([r for r in rows if r["tid"] == t and r["variant"] == v]) for v in VARS}
                    for t in TIDS if any(r["tid"] == t for r in rows)}}


def pairs(a, b, cluster):
    out = []
    for (h, v, t, s), r in sorted(by.items()):
        o = by.get((h, b, t, s))
        if v == a and o is not None:
            out.append((h if cluster == "house" else f"{h}|{t}|{s}", r["success"], o["success"]))
    return out


CMP = [("ours+llm", "ours"), ("ours+llm", "paper"), ("ours", "paper")]
rep["paired"] = {f"{a} vs {b}": {"houses": paired(pairs(a, b, "house"), rng),
                                 "task_x_start": paired(pairs(a, b, "ep"), rng)} for a, b in CMP}
rep["per_house_diff"] = {f"{a} vs {b}": {h: round(float(np.mean([x - y for c, x, y in pairs(a, b, "house") if c == h])), 3)
                                         for h in HOUSES} for a, b in CMP}
rep["failures"] = [{"episode": f"{r['house']} {r['tid']} s{r['seed']} {r['variant']}", "kind": r["kind"],
                    "beside": r.get("proposed_hit"), "end_m": r["end_dist_to_target_m"], "reason": r["end_reason"]}
                   for r in rows if not r["success"] and r["variant"] == "ours+llm"]
json.dump(rep, open(os.path.join(args.root, "report.json"), "w"), indent=1, ensure_ascii=False)

# --- markdown --------------------------------------------------------------------------------------------------------
f2 = lambda w: f"{w[0]:.0%}–{w[1]:.0%}"
L = [f"# Part 2, more scenes: {len(HOUSES)} new single-floor HM3D houses ({len(rows)} episodes)", "",
     "Headline = the new houses only. 00824 (development house, Steps 3–4) in the last column for reference.", "",
     "| | " + " | ".join(NAME[v] for v in VARS) + f" | 00824 ours + words | source |", "|---|" + "---|" * (len(VARS) + 2)]
V, D = rep["variants"], rep["dev_variants"]
line = lambda lab, fn, src, dv=True: L.append(f"| {lab} | " + " | ".join(fn(V[v]) for v in VARS) + f" | {fn(D['ours+llm']) if dv else '–'} | {src} |")
line("success", lambda x: f"{x['success']} = {x['rate']:.0%} [{f2(x['wilson95'])}]", "2 m, Anderson 2018; Wilson 1927")
line("wrong stops / out of steps", lambda x: f"{x['false_stops']} / {x['misses']}", "Part 1")
line("SPL", lambda x: str(x["spl"]), "Anderson 2018")
line("competitive ratio SP/PL", lambda x: str(x["competitive_ratio"]), "ATLAS Table 3: 0.59")
line("CLIP at visible answers", lambda x: str(x["clip_at_answers"]), "Part 1 diagnostic; A63")
line("LLaVA accuracy", lambda x: str(x["llava_accuracy"]), "Part 1 diagnostic")
line("mean path (m)", lambda x: str(x["path_m"]), "–")
line("peak GPU memory (GB)", lambda x: str(x["gpu_mem_peak_gb_max"]), "ATLAS Table 6: 9.68 (mapping only)")
L += ["", f"Starts within reach of an answer: {rep['within_reach_at_start'] or 'none'}", "",
      "Paired comparisons (same house, task and start). Interval: bootstrap over whole houses (primary) and over task × start:", ""]
for k, x in rep["paired"].items():
    hh, te = x["houses"], x["task_x_start"]
    L.append(f"- **{k}**: {hh['diff']:+.0%}, houses [{hh['ci95'][0]:+.0%}, {hh['ci95'][1]:+.0%}] ({hh['clusters']} houses), "
             f"task × start [{te['ci95'][0]:+.0%}, {te['ci95'][1]:+.0%}]; won {hh['ours_only']}, lost {hh['other_only']}, "
             f"McNemar p = {hh['mcnemar_p']} ({hh['n_pairs']} pairs); per house: "
             + ", ".join(f"{h} {d:+.0%}" for h, d in rep["per_house_diff"][k].items()))
L += ["", "Per house (success):", "", "| house | tasks | " + " | ".join(NAME[v] for v in VARS) + " |", "|---|---|" + "---|" * len(VARS)]
for h in HOUSES:
    tids = sorted({r["tid"] for r in rows if r["house"] == h}, key=TIDS.index)
    L.append(f"| {h} | {', '.join(tids)} | " + " | ".join(rep["per_house"][h][v]["success"] for v in VARS) + " |")
L += ["", "Per task (all new houses):", "", "| task | houses | " + " | ".join(NAME[v] for v in VARS) + " |", "|---|---|" + "---|" * len(VARS)]
for t, x in rep["per_task"].items():
    L.append(f"| {t} | {len({r['house'] for r in rows if r['tid'] == t})} | " + " | ".join(x[v]["success"] for v in VARS) + " |")
L += ["", "How episodes ended:", "", "| | " + " | ".join(NAME[v] for v in VARS) + " |", "|---|" + "---|" * len(VARS)]
for kd in KINDS:
    L.append(f"| {kd} | " + " | ".join(str(V[v]["kinds"][kd]) for v in VARS) + " |")
L += ["", "Ours + words, failures:", ""] + [f"- {x['episode']}: {x['kind']}, {x['end_m']} m" + (f", beside {x['beside']}" if x["beside"] else "")
                                            + f"; {x['reason']}" for x in rep["failures"]]
open(os.path.join(args.root, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

# --- plots -----------------------------------------------------------------------------------------------------------
plt.rcParams.update({"axes.facecolor": SURFACE, "figure.facecolor": SURFACE})


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color="#e4e3df", lw=0.8)
    ax.set_axisbelow(True)


# 1. success per house (+ pooled, + 00824)
groups = HOUSES + ["all new", "00824 (dev)"]
val = lambda g, v: (rep["per_house"][g][v]["rate"] if g in HOUSES else V[v]["rate"] if g == "all new" else D[v]["rate"])
fig, ax = plt.subplots(figsize=(12, 4.6))
w = 0.26
for i, v in enumerate(VARS):
    xs = np.arange(len(groups)) + (i - 1) * w
    ys = [val(g, v) or 0 for g in groups]
    ax.bar(xs, ys, w * 0.92, color=COLV[v], label=NAME[v])
    if v in V:
        lo, hi = V[v]["wilson95"]
        ax.errorbar(xs[-2], V[v]["rate"], yerr=[[V[v]["rate"] - lo], [hi - V[v]["rate"]]], color=INK, capsize=3, lw=1)
ax.axvline(len(HOUSES) - 0.5, color=INK2, lw=0.8, ls=":")
ax.set_xticks(range(len(groups)), groups)
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_ylabel("success (tasks × 3 starts)", color=INK2)
ax.set_title("Abstract tasks in houses the method was not built on (HM3D, single floor)", loc="left", fontweight="bold")
ax.legend(frameon=False, ncol=3, loc="upper left")
style(ax)
save(fig, "part2_scenes_houses")

# 2. per task, pooled over new houses
ts = list(rep["per_task"])
fig, ax = plt.subplots(figsize=(11, 4.2))
for i, v in enumerate(VARS):
    ax.bar(np.arange(len(ts)) + (i - 1) * w, [rep["per_task"][t][v]["rate"] or 0 for t in ts], w * 0.92, color=COLV[v], label=NAME[v])
nh = {t: len({r["house"] for r in rows if r["tid"] == t}) for t in ts}
ax.set_xticks(range(len(ts)), [f"{t}\n({nh[t]} houses)" for t in ts])
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_title("Per task, all new houses", loc="left", fontweight="bold")
ax.legend(frameon=False, ncol=3, loc="upper right")
style(ax)
save(fig, "part2_scenes_tasks")

# 3. how episodes ended
shade = {"success": 1.0, "stopped short (answer in view)": 0.65, "stopped beside a proposed non-answer": 0.45,
         "wrong object (no answer in view)": 0.3, "out of steps": 0.12}
hatch = {"stopped beside a proposed non-answer": "xx", "wrong object (no answer in view)": "//", "out of steps": ".."}
fig, ax = plt.subplots(figsize=(11, 3.4))
for i, v in enumerate(VARS):
    left, n = 0, sum(V[v]["kinds"].values())
    for kd in KINDS:
        c = V[v]["kinds"][kd]
        if c:
            ax.barh(i, c / n, left=left, color=COLV[v], alpha=shade[kd], hatch=hatch.get(kd, ""), edgecolor=SURFACE)
            ax.text(left + c / n / 2, i, str(c), ha="center", va="center", fontsize=9, color=INK)
            left += c / n
ax.set_yticks(range(len(VARS)), [NAME[v] for v in VARS])
ax.invert_yaxis()
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_title("How episodes ended (new houses)", loc="left", fontweight="bold")
ax.text(0, -0.62, "solid = success · light = stopped short, answer in view · xx = beside an object the LLM proposed but is not "
        "an answer · // = other wrong stop · dots = out of steps", fontsize=8, color=INK2, transform=ax.get_yaxis_transform())
style(ax)
ax.grid(False)
save(fig, "part2_scenes_outcomes")

# 4. paired effects: house-bootstrap interval + one dot per house
fig, ax = plt.subplots(figsize=(9, 3.2))
for i, (k, x) in enumerate(rep["paired"].items()):
    hh = x["houses"]
    ax.plot(hh["ci95"], [i, i], color=INK, lw=2)
    ax.plot(hh["diff"], i, "o", color=COL["ours"], ms=9)
    ds = list(rep["per_house_diff"][k].values())
    ax.scatter(ds, i + np.linspace(-0.18, 0.18, len(ds)), s=14, color=INK2, alpha=0.6, zorder=3)
    ax.text(1.02, i, f"{hh['diff']:+.0%}  p = {hh['mcnemar_p']}", va="center", fontsize=9, transform=ax.get_yaxis_transform())
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(range(len(rep["paired"])), [k.replace("ours+llm", "ours + words").replace(" vs ", "  vs  ") for k in rep["paired"]])
ax.invert_yaxis()
ax.set_xlim(-1, 1)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:+.0%}"))
ax.set_title("Paired success difference: 95% interval resampling whole houses (grey = each house)", loc="left",
             fontweight="bold", fontsize=10)
style(ax)
save(fig, "part2_scenes_effects")

# 5. CLIP at visible answers per variant, per house
fig, ax = plt.subplots(figsize=(11, 3.8))
for i, v in enumerate(VARS):
    ax.bar(np.arange(len(HOUSES)) + (i - 1) * w, [rep["per_house"][h][v]["clip_at_answers"] or 0 for h in HOUSES], w * 0.92,
           color=COLV[v], label=NAME[v])
ax.set_xticks(range(len(HOUSES)), HOUSES)
ax.set_ylim(0, 1)
ax.set_ylabel("mean CLIP relevancy\nat visible answers", color=INK2)
ax.set_title("Does CLIP light up the answers? (A63: confusers hid them under 'ours, phrase')", loc="left", fontweight="bold")
ax.legend(frameon=False, ncol=3)
style(ax)
save(fig, "part2_scenes_clip")
