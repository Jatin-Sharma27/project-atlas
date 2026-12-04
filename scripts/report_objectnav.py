"""Report for the official HM3D ObjectNav v2 runs (scripts/run_objectnav.py): official success / SPL per planner and
stop rule, paired comparisons (exact McNemar; 95% CI from a bootstrap over houses), and why episodes failed.

  python scripts/report_objectnav.py   -> outputs/objectnav_report/report.{json,md}

Inputs: outputs/objectnav/<scene>/*.json (Habitat path follower) and outputs/objectnav_atlaslp_v2/<scene>/*.json
(ATLAS's own motion-primitive planner). Success = the official rule: the robot called stop with geodesic <= 0.1 m to
a goal view point. Pairs = the same episode (scene, episode id, category) under both arms.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import mcnemar_exact, wilson  # noqa: E402

ROOTS = {"navmesh": "outputs/objectnav", "atlas": "outputs/objectnav_atlaslp_v3",   # v3 = exploration fix (A81, A83)
         # v4 (30 Nov): the paper's settings (R_map 10 m, release thresholds 0/0, planner 0.2 Hz; A85) + L13 fix
         "atlas_v4": "outputs/objectnav_atlaslp_v4",
         # VLFM (Yokoyama et al. 2024) ported to PyTorch 2.7 (scripts/run_vlfm.py, A88, A91): its own camera (640x480,
         # HFOV 79, 0.88 m), 30 deg turns, own depth map and PointNav policy; same episodes and success rule
         "vlfm": "outputs/vlfm",
         # plan item 2 (4 Dec): VLFM with our stop check (run_vlfm.py --check ours; pre-registered in docs/rounds.md)
         "vlfm_ours": "outputs/vlfm_ours"}
RULES = ("paper", "paperfinal", "ours", "vlfm", "vlfm+ours")   # paperfinal = the paper's check + our final drive (ablation, 30 Nov)
OUT = "outputs/objectnav_report"
B = 10000


def load():
    rows = {}
    for planner, root in ROOTS.items():
        for f in glob.glob(os.path.join(root, "*", "*.json")):
            if f.endswith("summary.json"):
                continue
            r = json.load(open(f))
            if "official" not in r:
                continue
            rows[(planner, r["variant"], r["scene"], str(r["episode_id"]), r["category"])] = r
    return rows


def why(r):
    o = r["official"]
    if o["success"]:
        return "success"
    if o["stopped"]:
        return "stopped, within 1 m of a view point" if o["dist_to_goal_m"] <= 1.0 else "stopped at the wrong place"
    if r.get("end_reason") == "max steps" or (str(r.get("variant")).startswith("vlfm") and r.get("steps", 0) >= o.get("max_steps", 500)):
        return "out of steps"
    return "gave up (not found)"


def arm(rows, planner, rule):
    return {k[2:]: r for k, r in rows.items() if k[0] == planner and k[1] == rule}


def paired(a, b, rng):
    """a, b: {(scene, ep, cat): row}. Difference a - b in official success on common episodes."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    d = np.array([a[k]["official"]["success"] - b[k]["official"]["success"] for k in keys], float)
    houses = sorted({k[0] for k in keys})
    idx = {h: np.array([i for i, k in enumerate(keys) if k[0] == h]) for h in houses}
    boots = [d[np.concatenate([idx[houses[i]] for i in rng.integers(0, len(houses), len(houses))])].mean()
             for _ in range(B)]
    w = sum(1 for k in keys if a[k]["official"]["success"] and not b[k]["official"]["success"])
    l_ = sum(1 for k in keys if b[k]["official"]["success"] and not a[k]["official"]["success"])
    per_house = {h: round(float(d[idx[h]].mean()), 3) for h in houses}
    return {"n_pairs": len(keys), "houses": len(houses), "diff": round(float(d.mean()), 3),
            "ci95_house_bootstrap": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
            "a_only": w, "b_only": l_, "mcnemar_p": float(f"{mcnemar_exact(w, l_):.3g}"), "per_house_diff": per_house,
            "houses_a_better": sum(v > 0 for v in per_house.values()), "houses_b_better": sum(v < 0 for v in per_house.values())}


def main():
    rng = np.random.default_rng(0)
    rows = load()
    arms = {}
    for planner in ROOTS:
        for rule in RULES:
            eps = arm(rows, planner, rule)
            if not eps:
                continue
            k, n = sum(r["official"]["success"] for r in eps.values()), len(eps)
            reasons = {}
            for r in eps.values():
                reasons[why(r)] = reasons.get(why(r), 0) + 1
            lp = [r["local_planner"] for r in eps.values() if isinstance(r.get("local_planner"), dict)]
            arms[f"{planner}/{rule}"] = {
                "episodes": n, "houses": len({x[0] for x in eps}), "success": k, "sr": round(k / n, 3),
                "sr_wilson95": [round(x, 3) for x in wilson(k, n)],
                "spl": round(float(np.mean([r["official"]["spl"] for r in eps.values()])), 3),
                "outcomes": reasons,
                "habitat_collisions_mean": round(float(np.mean([r.get("habitat_collisions") or 0 for r in eps.values()])), 1),
                "path_m_mean": round(float(np.mean([r.get("path_length_m") or 0 for r in eps.values()])), 2),
                "gpu_peak_gb_max": round(float(max(r.get("gpu_mem_peak_gb") or 0 for r in eps.values())), 2),
                "by_category": {c: f"{sum(r['official']['success'] for kk, r in eps.items() if kk[2] == c)}/"
                                   f"{sum(1 for kk in eps if kk[2] == c)}" for c in sorted({kk[2] for kk in eps})},
                "local_planner": ({"start_not_free": sum(x["start_not_free"] for x in lp), "plans": sum(x["plans"] for x in lp),
                                   "plan_fail": sum(x["plan_fail"] for x in lp), "robot_size": lp[0]["robot_size"]}
                                  if lp else "navmesh"),
            }
    comps = {}
    for planner in ROOTS:
        c = paired(arm(rows, planner, "ours"), arm(rows, planner, "paper"), rng)
        if c:
            comps[f"{planner}: ours vs paper"] = c
        # ablation: split ours - paper into the final drive (paperfinal - paper) and the check (ours - paperfinal)
        for a_, b_, lab in (("paperfinal", "paper", "final drive alone (paperfinal vs paper)"),
                            ("ours", "paperfinal", "our check alone (ours vs paperfinal)")):
            c = paired(arm(rows, planner, a_), arm(rows, planner, b_), rng)
            if c:
                comps[f"{planner}: {lab}"] = c
    for rule in RULES:
        c = paired(arm(rows, "atlas", rule), arm(rows, "navmesh", rule), rng)
        if c:
            comps[f"{rule}: ATLAS planner vs Habitat follower"] = c
        c = paired(arm(rows, "atlas_v4", rule), arm(rows, "atlas", rule), rng)
        if c:
            comps[f"{rule}: ATLAS planner v4 (paper settings + L13 fix) vs v3"] = c
    # VLFM against each of our systems on the same episodes (different robots/cameras: system vs system, not a rule test)
    for planner, rule in (("navmesh", "ours"), ("atlas_v4", "ours"), ("atlas_v4", "paper")):
        c = paired(arm(rows, planner, rule), arm(rows, "vlfm", "vlfm"), rng)
        if c:
            comps[f"{planner}/{rule} vs VLFM (ported)"] = c
    c = paired(arm(rows, "vlfm_ours", "vlfm+ours"), arm(rows, "vlfm", "vlfm"), rng)
    if c:   # same robot, camera and episodes: a stop-rule test (plan item 2)
        comps["VLFM + our check vs VLFM"] = c
    rep = {"arms": arms, "paired": comps,
           "definition": "official success: stop called and geodesic <= 0.1 m to a goal view point; SPL (Anderson 2018) "
                         "with the episode's geodesic start distance; 500 steps; HM3D ObjectNav v2 val, single-floor houses"}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=1)

    L = ["# Official HM3D ObjectNav v2 (val) results", "", rep["definition"] + ".", "",
         "| planner / stop rule | episodes | success (95% CI) | SPL | outcomes | Habitat collisions / ep |",
         "|---|---|---|---|---|---|"]
    for name, a in arms.items():
        oc = ", ".join(f"{k} {v}" for k, v in sorted(a["outcomes"].items(), key=lambda kv: -kv[1]))
        L.append(f"| {name} | {a['episodes']} ({a['houses']} houses) | {a['success']}/{a['episodes']} = {a['sr']:.0%} "
                 f"[{a['sr_wilson95'][0]:.0%}, {a['sr_wilson95'][1]:.0%}] | {a['spl']:.3f} | {oc} | {a['habitat_collisions_mean']} |")
    L += ["", "| comparison (A vs B) | pairs | A - B (95% CI, house bootstrap) | A only / B only | McNemar p | houses A better / B better |",
          "|---|---|---|---|---|---|"]
    for name, c in comps.items():
        L.append(f"| {name} | {c['n_pairs']} ({c['houses']} houses) | {100 * c['diff']:+.0f} pts "
                 f"[{100 * c['ci95_house_bootstrap'][0]:+.0f}, {100 * c['ci95_house_bootstrap'][1]:+.0f}] | "
                 f"{c['a_only']} / {c['b_only']} | {c['mcnemar_p']} | {c['houses_a_better']} / {c['houses_b_better']} |")
    L += ["", "By category (successes / episodes):", ""]
    for name, a in arms.items():
        L.append(f"- {name}: " + ", ".join(f"{k} {v}" for k, v in a["by_category"].items()))
    open(os.path.join(OUT, "report.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
