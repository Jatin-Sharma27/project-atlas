"""New direction: does dropping low-task-fit words (robot-sized 1.5B LLM, before driving) help? CPU only.

  python scripts/part2_fit_report.py -> outputs/part2/fit/report.{json,md}, outputs/plots/part2_fit_{houses,tasks}.png

Compares ours+llm+fit (Step 4's 7B words minus words a Qwen2.5-1.5B scores below tau = 0.439 for the task; frozen in
data/tasks/00824-Dd4bFSTQ8gi_decomposed_fit.json) with ours+llm (all the 7B's words), same house, task and start.

Held out: 00827 00848 00853 00871 00876 00880 (headline). Development: 00824 and 00813, where the 1.5B was chosen from
an offline replay; shown apart.

Every number, where it comes from and why it is here:
  success within 2 m of any frozen answer, Wilson 95%   Anderson 2018 / Wilson 1927 (as every Part 2 step)
  paired difference, bootstrap over HOUSES, McNemar     Efron & Tibshirani 1993 / McNemar 1947; houses as clusters
                                                        because the question is "does it hold in other houses"
  wrong stops                                           the failure the method targets (A64)
  offline replay vs real run                            does the cheap CPU replay (scripts/task_fit.py) predict the
                                                        real outcome? If yes, future word rules can be screened offline
  extra cost                                            the method adds a CPU step before driving and nothing on the
                                                        GPU (robot: RTX 4000 Ada SFF 20 GB, 32 GB RAM; paper Table 2)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from make_plots import COL, INK, INK2, load, plt, save  # noqa: E402
from stats import paired, wilson  # noqa: E402

HELD = ["00827-BAbdmeyTvMZ", "00848-ziup5kvtCCR", "00853-5cdEh9F2hJL", "00871-VBzV5z6i1WS", "00876-mv2HUxq3B53",
        "00880-Nfvxx8J5NCo"]
DEV = ["00824-Dd4bFSTQ8gi", "00813-svBbv1Pavdk"]
ROOT = os.environ.get("FIT_ROOT", "outputs/part2")
FOLDER = lambda s: f"{ROOT}/step4" if s.startswith("00824") else f"{ROOT}/scenes/{s}"
VARS = ["ours+llm", "ours+llm+fit"]
NAME = {"ours+llm": "Ours + all LLM words", "ours+llm+fit": "Ours + words that fit (1.5B)"}
COLV = {"ours+llm": "#9cc3ef", "ours+llm+fit": COL["ours"]}
OUT = "outputs/part2/fit"
os.makedirs(OUT, exist_ok=True)
FIT = json.load(open("data/tasks/00824-Dd4bFSTQ8gi_decomposed_fit.json"))
TAU = FIT["tau"]
FITS = {v["task"]: v["fit"] for v in FIT["tasks"].values()}
PRUNED = {v["task"]: v["pruned"] for v in FIT["tasks"].values()}
TIDS = ["rest", "wash", "cold", "meal", "toilet", "cook", "work", "warm"]


def rows_of(scenes):
    out = []
    for s in scenes:
        spec = {t["id"]: t for t in json.load(open(f"data/tasks/{s}_abstract.json"))["tasks"]}
        objs = json.load(open(f"data/targets/{s}_objects.json"))
        oc = np.array([o["center"][:2] for o in objs])
        for r in load(FOLDER(s)):
            if r.get("variant") not in VARS:
                continue
            r["tid"] = r.get("task_id") or next(k for k, t in spec.items() if t["task"] == r["task"])
            r["house"] = s[:5]
            r["confirmed"] = None
            if r.get("end_position") is not None:           # the word it stopped at (head-noun rule, as Step 4)
                d = np.linalg.norm(oc - np.asarray(r["end_position"][:2]), axis=1)
                for i in np.argsort(d)[:60]:
                    if d[i] > 2.5:
                        break
                    c = objs[i]["category"].lower()
                    w = next((w for w in (r.get("llm_words") or []) if c.split()[-1] == w.split()[-1]), None)
                    if w:
                        r["confirmed"] = (w, c)
                        break
            out.append(r)
    return out


def summary(rs):
    k, n = sum(bool(r["success"]) for r in rs), len(rs)
    sp = [r["spl"] for r in rs if r.get("spl") is not None]
    return {"n": n, "success": k, "rate": round(k / n, 3) if n else None, "wilson95": [round(x, 3) for x in wilson(k, n)] if n else None,
            "wrong_stops": sum(bool(r["false_stop"]) for r in rs), "out_of_steps": sum(bool(r.get("miss")) for r in rs),
            "spl": round(float(np.mean(sp)), 3) if sp else None,
            "path_m": round(float(np.mean([r["path_length_m"] for r in rs if r.get("path_length_m") is not None])), 1) if rs else None,
            "gpu_peak_gb": max((r["gpu_mem_peak_gb"] for r in rs if r.get("gpu_mem_peak_gb")), default=None)}


def pairs(rs, cluster):
    by = {(r["house"], r["variant"], r["tid"], int(r["seed"])): r for r in rs}
    out = []
    for (h, v, t, s), r in sorted(by.items()):
        o = by.get((h, "ours+llm", t, s))
        if v == "ours+llm+fit" and o is not None:
            out.append((h if cluster == "house" else f"{h}|{t}|{s}", r["success"], o["success"]))
    return out, by


rng = np.random.default_rng(0)
rep = {"tau": TAU, "pruned": PRUNED}
L = ["# New direction: drop the LLM words a robot-sized model scores as a poor fit", "",
     f"ours+llm+fit = Step 4's 7B words minus those Qwen2.5-1.5B (CPU, before driving) scores below tau = {TAU} "
     "(chosen on 00824's labels only). Same houses, tasks and starts as ours+llm.", ""]
for label, scenes in (("held-out houses (headline)", HELD), ("development houses (1.5B chosen here)", DEV)):
    rs = rows_of(scenes)
    houses = sorted({r["house"] for r in rs})
    pe, by = pairs(rs, "ep")
    ph, _ = pairs(rs, "house")
    done = {(h, t, s) for (h, v, t, s) in by if v == "ours+llm+fit"}
    rsp = [r for r in rs if (r["house"], r["tid"], int(r["seed"])) in done]     # only pairs both rules ran
    S = {v: summary([r for r in rsp if r["variant"] == v]) for v in VARS}
    sec = {"houses": houses, "variants": S}
    if pe:
        sec["paired_houses"] = paired(ph, rng)
        sec["paired_task_x_start"] = paired(pe, rng)
    # episode changes, and the offline replay's prediction for each
    ch = []
    for (h, v, t, s), r in sorted(by.items()):
        if v != "ours+llm+fit":
            continue
        o = by.get((h, "ours+llm", t, s))
        if o is None:
            continue
        cw = o.get("confirmed")
        pred = None
        if cw and cw[0] in PRUNED.get(o["task"], []):
            pred = "lose success" if o["success"] else "prevent wrong stop"
        ch.append({"episode": f"{h} {t} s{s}", "all_words": "success" if o["success"] else ("wrong stop" if o["false_stop"] else "out of steps"),
                   "fit_words": "success" if r["success"] else ("wrong stop" if r["false_stop"] else "out of steps"),
                   "all_words_stopped_at": cw and cw[1], "fit_words_stopped_at": r.get("confirmed") and r["confirmed"][1],
                   "replay_predicted": pred})
    sec["changes"] = [c for c in ch if c["all_words"] != c["fit_words"] or c["replay_predicted"]]
    pr = [c for c in ch if c["replay_predicted"]]
    sec["replay_check"] = {"predicted": len(pr),
                           "prevent_wrong_stop_came_true": sum(c["replay_predicted"] == "prevent wrong stop" and c["fit_words"] != "wrong stop" for c in pr),
                           "prevent_wrong_stop_predicted": sum(c["replay_predicted"] == "prevent wrong stop" for c in pr),
                           "became_success": sum(c["replay_predicted"] == "prevent wrong stop" and c["fit_words"] == "success" for c in pr)}
    sec["per_task"] = {t: {v: summary([r for r in rsp if r["tid"] == t and r["variant"] == v]) for v in VARS}
                       for t in TIDS if any(r["tid"] == t for r in rsp)}
    sec["per_house"] = {h: {v: summary([r for r in rsp if r["house"] == h and r["variant"] == v]) for v in VARS} for h in houses}
    rep[label] = sec

    f2 = lambda w: f"{w[0]:.0%}–{w[1]:.0%}"
    L += [f"## {label}: {', '.join(houses)} ({S['ours+llm+fit']['n']} paired episodes)", "",
          "| | " + " | ".join(NAME[v] for v in VARS) + " | source |", "|---|---|---|---|"]
    if not S["ours+llm+fit"]["n"]:
        L += ["| (not run yet) | | | |", ""]
        continue
    L.append("| success | " + " | ".join(f"{S[v]['success']}/{S[v]['n']} = {S[v]['rate']:.0%} [{f2(S[v]['wilson95'])}]" for v in VARS) + " | 2 m; Wilson 1927 |")
    L.append("| wrong stops | " + " | ".join(str(S[v]["wrong_stops"]) for v in VARS) + " | the targeted failure (A64) |")
    L.append("| out of steps | " + " | ".join(str(S[v]["out_of_steps"]) for v in VARS) + " | – |")
    L.append("| SPL | " + " | ".join(str(S[v]["spl"]) for v in VARS) + " | Anderson 2018 |")
    L.append("| mean path (m) | " + " | ".join(str(S[v]["path_m"]) for v in VARS) + " | – |")
    L.append("| peak GPU (GB) | " + " | ".join(str(S[v]["gpu_peak_gb"]) for v in VARS) + " | robot card 20 GB |")
    if pe:
        hh, te = sec["paired_houses"], sec["paired_task_x_start"]
        L += ["", f"**Paired, fit − all words:** {hh['diff']:+.0%}, houses [{hh['ci95'][0]:+.0%}, {hh['ci95'][1]:+.0%}] "
                  f"({hh['clusters']} houses), task × start [{te['ci95'][0]:+.0%}, {te['ci95'][1]:+.0%}]; won {hh['ours_only']}, "
                  f"lost {hh['other_only']}, exact McNemar p = {hh['mcnemar_p']} ({hh['n_pairs']} pairs)."]
    rc = sec["replay_check"]
    L += ["", f"**Offline replay vs real run:** the replay flagged {rc['predicted']} episodes; of "
              f"{rc['prevent_wrong_stop_predicted']} predicted prevented wrong stops, {rc['prevent_wrong_stop_came_true']} "
              f"did not end in a wrong stop and {rc['became_success']} became successes.", "",
          "Per task (success, all words → fit words; wrong stops in brackets):", ""]
    for t, x in sec["per_task"].items():
        L.append(f"- {t}: {x['ours+llm']['success']}/{x['ours+llm']['n']} ({x['ours+llm']['wrong_stops']}) → "
                 f"{x['ours+llm+fit']['success']}/{x['ours+llm+fit']['n']} ({x['ours+llm+fit']['wrong_stops']})"
                 + (f"; dropped: {', '.join(PRUNED[next(r['task'] for r in rsp if r['tid'] == t)])}" if PRUNED.get(next(r['task'] for r in rsp if r['tid'] == t)) else "; nothing dropped"))
    L += ["", "Episodes that changed (or that the replay flagged):", ""]
    for c in sec["changes"]:
        L.append(f"- {c['episode']}: {c['all_words']} (at {c['all_words_stopped_at']}) → {c['fit_words']} "
                 f"(at {c['fit_words_stopped_at']})" + (f"; replay predicted: {c['replay_predicted']}" if c["replay_predicted"] else ""))
    L.append("")
json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=1, ensure_ascii=False)
open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

# --- plots -------------------------------------------------------------------------------------------------------------
H = rep["held-out houses (headline)"]
if H["variants"]["ours+llm+fit"]["n"]:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a, (key, groups) in zip(ax, (("per_house", H["houses"]), ("per_task", list(H["per_task"])))):
        x = np.arange(len(groups))
        for i, v in enumerate(VARS):
            ys = [H[key][g][v]["rate"] or 0 for g in groups]
            a.bar(x + (i - 0.5) * 0.38, ys, 0.36, color=COLV[v], label=NAME[v])
            for xx, g in zip(x, groups):
                a.text(xx + (i - 0.5) * 0.38, (H[key][g][v]["rate"] or 0) + 0.02, str(H[key][g][v]["wrong_stops"]),
                       ha="center", fontsize=7, color=INK2)
        a.set_xticks(x, groups, fontsize=8)
        a.set_ylim(0, 1.1)
        a.set_ylabel("success rate")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_title("Held-out houses (numbers above bars = wrong stops)", fontsize=10, color=INK, loc="left")
    ax[1].set_title("Per task, held-out houses", fontsize=10, color=INK, loc="left")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "part2_fit_effect.png")
