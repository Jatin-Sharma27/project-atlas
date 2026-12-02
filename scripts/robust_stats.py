"""Robustness checks for the official ObjectNav comparisons (A93). Reads the same episode files as report_objectnav.py.

  python scripts/robust_stats.py   -> outputs/objectnav_report/robust.{json,md}

Why: runs are not repeatable across GPU nodes (A87, A90), episodes share houses, and single paired tests can hang on a
few episodes. For each comparison this adds:
  1. fragility: how many 'A only' wins must turn into ties (or into 'B only' losses) before McNemar p >= 0.05;
  2. a house-level exact sign-flip permutation test (the 8 houses are the independent units, episodes are not);
  3. the matched-pairs odds ratio b / c with an exact 95% CI (Clopper-Pearson on b / (b + c));
  4. pooled evidence over the three independent runs of every episode (Habitat follower, ATLAS planner v3, v4): an
     exact per-episode sign-flip test on the summed differences, and a house-level one. Valid under the null that,
     within each episode, the two rules are exchangeable in every run; run-to-run noise is averaged, not ignored;
  5. sensitivity to the success definition: official (<= 0.1 m to a view point) vs 'stopped within 1 m of a view
     point' (the radius the paper and VLFM use for success);
  6. power: chance a re-run of the same size gives p < 0.05, and episodes needed for 80%, at the observed rates.
"""
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import beta, binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_objectnav import OUT, arm, load  # noqa: E402
from stats import mcnemar_exact  # noqa: E402


def succ(r, near=False):
    o = r["official"]
    return int(o["success"] or (near and o["stopped"] and o["dist_to_goal_m"] <= 1.0))


def diffs(a, b, near=False):
    keys = sorted(set(a) & set(b))
    return keys, np.array([succ(a[k], near) - succ(b[k], near) for k in keys])


def fragility(w, l_):
    """Smallest number of 'A only' wins changed (to ties / to losses) that makes McNemar p >= 0.05."""
    out = {}
    for how in ("to_tie", "to_loss"):
        k = 0
        while k <= w and mcnemar_exact(w - k, l_ + (k if how == "to_loss" else 0)) < 0.05:
            k += 1
        out[how] = k
    return out


def odds_ratio(w, l_):
    if w + l_ == 0:
        return None
    lo = beta.ppf(0.025, w, l_ + 1) if w else 0.0
    hi = beta.ppf(0.975, w + 1, l_) if l_ else 1.0
    f = lambda p: p / (1 - p) if p < 1 else float("inf")  # noqa: E731
    return {"or": round(w / l_, 2) if l_ else float("inf"), "ci95": [round(f(lo), 2), round(f(hi), 2)]}


def house_signflip(keys, d):
    """Exact two-sided sign-flip test on the per-house mean differences."""
    houses = sorted({k[0] for k in keys})
    m = np.array([d[[i for i, k in enumerate(keys) if k[0] == h]].mean() for h in houses])
    obs = abs(m.mean())
    null = [abs((m * np.array(s)).mean()) for s in itertools.product((1, -1), repeat=len(m))]
    return {"houses": len(m), "p": round(float(np.mean(np.array(null) >= obs - 1e-12)), 4)}


def episode_signflip(d):
    """Exact two-sided sign-flip test on per-episode integer differences (sum over runs), by convolution."""
    d = d[d != 0].astype(int)
    if len(d) == 0:
        return 1.0
    dist = {0: 1.0}
    for x in d:
        nd = {}
        for s, p in dist.items():
            for v in (x, -x):
                nd[s + v] = nd.get(s + v, 0.0) + p / 2
        dist = nd
    obs = abs(int(d.sum()))
    return round(sum(p for s, p in dist.items() if abs(s) >= obs), 6)


def power(pw, pl, n, n_sim=20000, rng=None):
    """Chance of McNemar p < 0.05 when running n episodes with discordant rates pw (A only) and pl (B only)."""
    draws = rng.multinomial(n, [pw, pl, 1 - pw - pl], size=n_sim)
    cache = {}
    hit = 0
    for a, b, _ in draws:
        key = (a, b)
        if key not in cache:
            cache[key] = mcnemar_exact(int(a), int(b)) < 0.05
        hit += cache[key]
    return hit / n_sim


def compare(a, b, rng, near=False):
    keys, d = diffs(a, b, near)
    w, l_ = int((d > 0).sum()), int((d < 0).sum())
    n = len(keys)
    out = {"pairs": n, "diff_pts": round(100 * d.mean(), 1), "a_only": w, "b_only": l_,
           "mcnemar_p": float(f"{mcnemar_exact(w, l_):.3g}"), "fragility": fragility(w, l_),
           "odds_ratio": odds_ratio(w, l_), "house_signflip": house_signflip(keys, d)}
    if not near and w + l_:
        out["power_same_n"] = round(power(w / n, l_ / n, n, rng=rng), 2)
        need = next((m for m in range(12, 20 * n, 12) if power(w / n, l_ / n, m, 4000, rng) >= 0.8), None)
        out["episodes_for_80pct_power"] = need
    return out


def repeat_readout(rows):
    """A90 noise repeat: the v3 config re-run on 2 houses (outputs/objectnav_atlaslp_v3_repeat) vs the original v3 run."""
    import glob
    rep = {}
    for f in glob.glob("outputs/objectnav_atlaslp_v3_repeat/*/*.json"):
        if f.endswith("summary.json"):
            continue
        r = json.load(open(f))
        if "official" in r:
            rep[(r["variant"], r["scene"], str(r["episode_id"]), r["category"])] = r
    if not rep:
        return None
    again = lambda rule: {k[1:]: r for k, r in rep.items() if k[0] == rule}  # noqa: E731
    out = {"per_rule": {}}
    for rule in ("paper", "ours"):
        a, b = again(rule), arm(rows, "atlas", rule)
        keys = sorted(set(a) & set(b))
        s1, s2 = [succ(b[k]) for k in keys], [succ(a[k]) for k in keys]
        out["per_rule"][rule] = {"episodes": len(keys), "agree": sum(x == y for x, y in zip(s1, s2)),
                                 "success_v3": sum(s1), "success_repeat": sum(s2),
                                 "flip_success_to_fail": sum(x and not y for x, y in zip(s1, s2)),
                                 "flip_fail_to_success": sum(y and not x for x, y in zip(s1, s2))}
    rep_keys = {k[1:] for k in rep}
    for label, src in (("original v3", lambda rule: arm(rows, "atlas", rule)), ("repeat", again)):
        o, pp = src("ours"), src("paper")
        keys = sorted(set(o) & set(pp) & rep_keys)
        w = sum(1 for k in keys if succ(o[k]) and not succ(pp[k]))
        l_ = sum(1 for k in keys if succ(pp[k]) and not succ(o[k]))
        out[f"paired ours vs paper, {label}"] = {"pairs": len(keys), "ours_only": w, "paper_only": l_,
                                                  "mcnemar_p": float(f"{mcnemar_exact(w, l_):.3g}")}
    return out


def main():
    rng = np.random.default_rng(0)
    rows = load()
    single = [("navmesh", "ours", "paper"), ("atlas", "ours", "paper"), ("atlas_v4", "ours", "paper"),
              ("atlas_v4", "paperfinal", "paper"), ("atlas_v4", "ours", "paperfinal")]
    rep = {"single": {}, "near_miss_1m": {}, "pooled": {}}
    for p, a, b in single:
        name = f"{p}: {a} vs {b}"
        rep["single"][name] = compare(arm(rows, p, a), arm(rows, p, b), rng)
        rep["near_miss_1m"][name] = compare(arm(rows, p, a), arm(rows, p, b), rng, near=True)

    for label, planners in (("ATLAS planner, v3 + v4 (2 runs)", ("atlas", "atlas_v4")),
                            ("all three runs (follower, ATLAS v3, ATLAS v4)", ("navmesh", "atlas", "atlas_v4"))):
        per = [diffs(arm(rows, p, "ours"), arm(rows, p, "paper")) for p in planners]
        common = sorted(set.intersection(*[set(k) for k, _ in per]))
        tot = np.zeros(len(common), int)
        for keys, d in per:
            pos = {k: i for i, k in enumerate(keys)}
            tot += np.array([d[pos[k]] for k in common])
        w = sum(int(((d > 0)).sum()) for _, d in per)
        l_ = sum(int(((d < 0)).sum()) for _, d in per)
        rep["pooled"][label] = {
            "episodes": len(common), "runs": len(planners), "diff_pts": round(100 * tot.mean() / len(planners), 1),
            "ours_only_total": w, "paper_only_total": l_, "mh_odds_ratio": round(w / l_, 2) if l_ else None,
            "episode_signflip_p": episode_signflip(tot), "house_signflip": house_signflip(common, tot.astype(float)),
            "episodes_net_ours / net_paper / tied": [int((tot > 0).sum()), int((tot < 0).sum()), int((tot == 0).sum())]}

    rep["noise_repeat"] = repeat_readout(rows)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, "robust.json"), "w"), indent=1)

    L = ["# Robustness of the paired comparisons (A93)", "",
         "Official success unless stated. Fragility = 'A only' wins that must change before McNemar p >= 0.05.", "",
         "| comparison | pairs | A - B | A only / B only | McNemar p | fragile: to tie / to loss | odds ratio [95%] | "
         "house sign-flip p (8 houses) | power at same n | episodes for 80% power |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n, c in rep["single"].items():
        o = c["odds_ratio"] or {"or": "-", "ci95": ["-", "-"]}
        L.append(f"| {n} | {c['pairs']} | {c['diff_pts']:+} pts | {c['a_only']} / {c['b_only']} | {c['mcnemar_p']:.3g} | "
                 f"{c['fragility']['to_tie']} / {c['fragility']['to_loss']} | {o['or']} [{o['ci95'][0]}, {o['ci95'][1]}] | "
                 f"{c['house_signflip']['p']} | {c.get('power_same_n', '-')} | {c.get('episodes_for_80pct_power', '-')} |")
    L += ["", "## Pooled over independent runs of the same episodes (ours vs paper)", "",
          "| runs | episodes | mean A - B | ours only / paper only (all runs) | MH odds ratio | episode sign-flip p | "
          "house sign-flip p | episodes net ours / net paper / tied |", "|---|---|---|---|---|---|---|---|"]
    for n, c in rep["pooled"].items():
        L.append(f"| {n} | {c['episodes']} | {c['diff_pts']:+} pts | {c['ours_only_total']} / {c['paper_only_total']} | "
                 f"{c['mh_odds_ratio']} | {c['episode_signflip_p']} | {c['house_signflip']['p']} | "
                 f"{' / '.join(map(str, c['episodes_net_ours / net_paper / tied']))} |")
    L += ["", "## Sensitivity: success = stopped within 1 m of a goal view point", "",
          "| comparison | A - B | A only / B only | McNemar p | house sign-flip p |", "|---|---|---|---|---|"]
    for n, c in rep["near_miss_1m"].items():
        L.append(f"| {n} | {c['diff_pts']:+} pts | {c['a_only']} / {c['b_only']} | {c['mcnemar_p']:.4g} | {c['house_signflip']['p']} |")
    nr = rep["noise_repeat"]
    if nr:
        L += ["", "## Noise repeat (A90): same v3 config, same episodes, run again", "",
              "| rule | episodes | same outcome | successes v3 -> repeat | success -> fail | fail -> success |",
              "|---|---|---|---|---|---|"]
        for rule, c in nr["per_rule"].items():
            L.append(f"| {rule} | {c['episodes']} | {c['agree']} | {c['success_v3']} -> {c['success_repeat']} | "
                     f"{c['flip_success_to_fail']} | {c['flip_fail_to_success']} |")
        L += [""] + [f"- {k}: {v['pairs']} pairs, ours only {v['ours_only']} / paper only {v['paper_only']}, "
                     f"McNemar p = {v['mcnemar_p']}" for k, v in nr.items() if k.startswith("paired")]
    open(os.path.join(OUT, "robust.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
