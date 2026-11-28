"""Part 1 success at a stricter radius, from the saved end positions (no new runs; limitation "2 m success radius").

Part 1 counts a success when the robot says "found" with its end point within 2 m (2D) of a target instance
(atlas_sim.metrics.SUCCESS_RADIUS). The ObjectNav challenge uses 1 m (Batra et al. 2020). This re-scores every Part 1
episode at 1 m and 2 m from the same end_dist_to_target_m the scores were built from (rescored.csv where a scene was
re-labelled, A54), pairs ours with the paper's rule on the same task and start, and reports an exact McNemar test.

  python scripts/rescore_radius.py   -> outputs/stats/radius.md (+ radius.json)
"""
import glob
import json
import os
import sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats  # noqa: E402

RADII = (1.0, 2.0)
UNSEEN = ("mp3d_17DRP", "apt_0", "apt_3")


def load(folder):
    out = []
    for r in stats.outcomes(folder):
        e = json.load(open(os.path.join(folder, r["episode"] + ".json")))
        d = r.get("end_dist_to_target_m", e.get("end_dist_to_target_m"))
        found = r.get("stopped_found", e.get("stopped_found"))
        found = found in (True, "True")
        out.append({"key": (r["task"], str(r["seed"])), "variant": r["variant"], "found": found,
                    "d": float(d) if d not in (None, "", "None") else float("inf")})
    return out


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def score(rows, radius):
    by = {}
    for r in rows:
        if r["variant"] in ("ours", "paper"):
            by.setdefault(r["key"], {})[r["variant"]] = r["found"] and r["d"] <= radius
    pairs = [v for v in by.values() if len(v) == 2]
    o, p = sum(v["ours"] for v in pairs), sum(v["paper"] for v in pairs)
    b = sum(v["ours"] and not v["paper"] for v in pairs)
    c = sum(v["paper"] and not v["ours"] for v in pairs)
    return {"n": len(pairs), "ours": o, "paper": p, "ours_only": b, "paper_only": c, "p": mcnemar(b, c)}


def main():
    folders = dict(stats.SCENES)
    folders.update({os.path.basename(d): d for d in sorted(glob.glob(os.path.join(stats.EXTRA, "*")))
                    if os.path.isdir(d) and glob.glob(os.path.join(d, "*.json"))})
    data = {k: load(f) for k, f in folders.items()}
    data["all unseen"] = [r | {"key": (s,) + r["key"]} for s in UNSEEN if s in data for r in data[s]]
    res = {k: {str(rad): score(rows, rad) for rad in RADII} for k, rows in data.items()}

    pc = lambda k, n: f"{k}/{n} = {100 * k / n:.0f}%" if n else "-"
    lines = ["# Part 1 at 1 m and 2 m (saved end positions, no new runs)", "",
             "Success = said found and ended within the radius (2D) of a target instance. Paired on task + start; "
             "exact McNemar on the discordant pairs. Source: `python scripts/rescore_radius.py`.", "",
             "| scene | radius | paper's rule | ours | ours only / paper only | McNemar p |", "|---|---|---|---|---|---|"]
    for k, rr in res.items():
        for rad, s in rr.items():
            lines.append(f"| {k} | {float(rad):.0f} m | {pc(s['paper'], s['n'])} | {pc(s['ours'], s['n'])} | "
                         f"{s['ours_only']} / {s['paper_only']} | {s['p']:.2g} |")
    os.makedirs("outputs/stats", exist_ok=True)
    open("outputs/stats/radius.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump(res, open("outputs/stats/radius.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
