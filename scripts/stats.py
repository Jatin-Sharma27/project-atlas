"""How sure are we? Confidence intervals and paired tests for the stop-rule comparisons (Round 7, step 2).

Every method ran the same (target, start) episodes, so comparisons are *paired*:
  - success rate per method with a Wilson 95% interval (good at small n and at 0% / 100%)
  - ours minus baseline: difference in success with a 95% *cluster* bootstrap interval. Episodes are resampled in
    clusters of (scene, target, start position), where starts closer than 1 m count as one position: in the apartment
    seeds 0 and 1 share a start (A51) and only differ in heading, so they are not independent
  - exact McNemar test on the discordant pairs (ours right / other wrong vs. the reverse), two-sided
Outcomes come from each folder's rescored.csv (scripts/rescore.py) when present, otherwise from the episode files.

  python scripts/stats.py      -> outputs/stats/stats.json, outputs/stats/stats.md (table), printed summary
"""
import csv
import glob
import json
import math
import os

import numpy as np

SCENES = {"apartment": "outputs/round5/apartment", "mp3d_17DRP": "outputs/round6/mp3d"}
EXTRA = "outputs/round7"          # Round 7 scenes (one sub-folder per scene) are picked up automatically
OUT = "outputs/stats"
B = 10000


def outcomes(folder):
    path = os.path.join(folder, "rescored.csv")
    if os.path.exists(path):
        rows = list(csv.DictReader(open(path)))
        for r in rows:
            r["success"] = r["success"] == "True"
    else:
        rows = []
        for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
            e = json.load(open(f))
            if "task" in e and "success" in e:
                rows.append({"task": e["task"], "variant": e.get("variant") or e["stop_rule"], "seed": e.get("seed"),
                             "success": bool(e["success"]), "episode": os.path.basename(f)[:-5]})
    for r in rows:                                      # start position (Habitat x, y, z) from the episode file
        r["start"] = json.load(open(os.path.join(folder, r["episode"] + ".json"))).get("start")
    return rows


def start_clusters(rows, radius=1.0):
    """seed -> cluster id; seeds whose starts lie within `radius` m (on the floor) are one start position"""
    starts = {}
    for r in rows:
        if r.get("start") is not None:
            starts.setdefault(str(r["seed"]), np.array(r["start"], float)[[0, 2]])
    seeds, parent = sorted(starts), {}
    find = lambda a: a if parent.get(a, a) == a else find(parent[a])
    for i, a in enumerate(seeds):
        for b in seeds[i + 1:]:
            if np.linalg.norm(starts[a] - starts[b]) < radius:
                parent[find(b)] = find(a)
    return {s: find(s) for s in seeds}


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(pairs, rng):
    """pairs: [(cluster, ours_ok, other_ok)] -> difference, bootstrap CI, McNemar p"""
    d = np.array([o - x for _, o, x in pairs], float)
    clusters = sorted({c for c, _, _ in pairs})
    idx = {c: np.array([i for i, p in enumerate(pairs) if p[0] == c]) for c in clusters}
    boots = []
    for _ in range(B):
        pick = rng.integers(0, len(clusters), len(clusters))
        sel = np.concatenate([idx[clusters[i]] for i in pick])
        boots.append(d[sel].mean())
    b = sum(1 for _, o, x in pairs if o and not x)
    c = sum(1 for _, o, x in pairs if x and not o)
    return {"n_pairs": len(pairs), "clusters": len(clusters), "diff": round(float(d.mean()), 3),
            "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
            "ours_only": b, "other_only": c, "mcnemar_p": round(mcnemar_exact(b, c), 4)}


def main():
    rng = np.random.default_rng(0)
    scenes = dict(SCENES)
    for d in sorted(glob.glob(os.path.join(EXTRA, "*"))):
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*_s*.json")):
            scenes[f"replicacad_{os.path.basename(d)}"] = d
    result, pooled = {}, {}
    for name, folder in scenes.items():
        rows = outcomes(folder)
        if not rows:
            continue
        cl = start_clusters(rows)
        cluster = lambda r: cl.get(str(r["seed"]), str(r["seed"]))
        by = {}
        for r in rows:
            by.setdefault(r["variant"], {})[(r["task"], str(r["seed"]))] = r
        rates = {}
        for v, eps in by.items():
            k, n = sum(e["success"] for e in eps.values()), len(eps)
            rates[v] = {"n": n, "success": round(k / n, 3), "wilson95": [round(x, 3) for x in wilson(k, n)]}
        comps = {}
        for v in by:
            if v == "ours" or "ours" not in by:
                continue
            keys = sorted(set(by["ours"]) & set(by[v]))
            pairs = [(f"{name}|{k[0]}|{cluster(by['ours'][k])}", by["ours"][k]["success"], by[v][k]["success"])
                     for k in keys]
            comps[f"ours_vs_{v}"] = paired(pairs, rng)
            pooled.setdefault(v, []).extend(pairs)
        result[name] = {"folder": folder, "start_clusters": cl, "rates": rates, "paired": comps}
    result["pooled"] = {f"ours_vs_{v}": paired(p, rng) for v, p in pooled.items()
                        if len({c.split("|")[0] for c, _, _ in p}) > 1}
    # the apartment was used to design the stop rule (Round 4); the other houses were never used for tuning
    unseen = {v: [x for x in p if not x[0].startswith("apartment|")] for v, p in pooled.items()}
    result["pooled_unseen"] = {f"ours_vs_{v}": paired(p, rng) for v, p in unseen.items()
                               if len({c.split("|")[0] for c, _, _ in p}) > 1}
    os.makedirs(OUT, exist_ok=True)
    json.dump(result, open(os.path.join(OUT, "stats.json"), "w"), indent=1)

    lines = ["| scene | method | success (95% CI) | ours − method (95% CI) | ours-only / method-only wins | McNemar p |",
             "|---|---|---|---|---|---|"]
    for name, r in result.items():
        if name in ("pooled", "pooled_unseen"):
            continue
        for v, s in sorted(r["rates"].items(), key=lambda kv: kv[0] != "paper"):
            c = r["paired"].get(f"ours_vs_{v}")
            lines.append(f"| {name} | {v} | {s['success']:.0%} ({s['wilson95'][0]:.0%}–{s['wilson95'][1]:.0%}), "
                         f"n={s['n']} | " + (f"{c['diff']:+.0%} ({c['ci95'][0]:+.0%} to {c['ci95'][1]:+.0%}) | "
                                             f"{c['ours_only']} / {c['other_only']} | {c['mcnemar_p']:.3f} |"
                                             if c else "– | – | – |"))
    for label, key in (("**all houses**", "pooled"), ("**unseen houses**", "pooled_unseen")):
      for k, c in result[key].items():
        lines.append(f"| {label} | {k[8:]} | – | {c['diff']:+.0%} ({c['ci95'][0]:+.0%} to {c['ci95'][1]:+.0%}),"
                     f" n={c['n_pairs']} | {c['ours_only']} / {c['other_only']} | {c['mcnemar_p']:.3f} |")
    open(os.path.join(OUT, "stats.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
