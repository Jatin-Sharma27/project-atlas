"""Plan item 3: re-score the abstract-task runs (7 held-out HM3D houses, outputs/part2/scenes/) with an answer key
written blind by two labellers (labelling/README.md), instead of our own key (data/tasks/<scene>_abstract.json).
No GPU: success = the robot reported a find (stopped_found) and its end position is within 2 m of the floor footprint
of any object whose category the key accepts for that task (atlas_sim/metrics.py, SUCCESS_RADIUS, footprints).

  python scripts/rescore_abstract.py --check-old                       # must reproduce every logged success
  python scripts/rescore_abstract.py --key both                        # labellers A and B both said Y (the claim)
  python scripts/rescore_abstract.py --key either                      # sensitivity
"""
import argparse
import csv
import glob
import json
import os
import sys
from math import comb

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.metrics import SUCCESS_RADIUS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--runs", default="outputs/part2/scenes")
p.add_argument("--key", choices=["both", "either", "A", "B"], default="both")
p.add_argument("--labels", default="labelling")
p.add_argument("--check-old", action="store_true", help="re-score with our old key and compare with the logged success")
p.add_argument("--out", default="outputs/part2/rescored")
args = p.parse_args()

rows = [json.load(open(f)) for f in glob.glob(os.path.join(args.runs, "*", "*.json"))]
rows = [r for r in rows if "variant" in r and "end_position" in r]
OBJ = {}


def objects(scene):
    if scene not in OBJ:
        d = json.load(open(f"data/targets/{scene}_objects.json"))
        OBJ[scene] = d.get("objects", d) if isinstance(d, dict) else d
    return OBJ[scene]


def dist_to(objs, xy):
    if not objs:
        return float("inf")
    c = np.asarray([o["center"][:2] for o in objs], float)
    half = np.asarray([[o["size"][0] / 2, o["size"][2] / 2] for o in objs], float)
    gap = np.maximum(np.abs(c - np.asarray(xy)[None]) - half, 0)
    return float(np.min(np.linalg.norm(gap, axis=1)))


def one(who):
    """Categories labeller `who` marked Y, per task id ('?' and empty count as no)."""
    with open(os.path.join(args.labels, f"labeller_{who}.csv"), encoding="utf-8-sig") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        tids = [h.split(":")[0].strip() for h in head[1:]]
        key = {t: set() for t in tids}
        for row in rd:
            for t, v in zip(tids, row[1:]):
                if v.strip().upper() == "Y":
                    key[t].add(row[0].strip())
    return key


def read_key():
    if args.key in ("A", "B"):
        return one(args.key)
    a, b = one("A"), one("B")
    return {t: (a[t] & b[t]) if args.key == "both" else (a[t] | b[t]) for t in a}


def kappa(a, b, cats):
    """Cohen's kappa per task over all categories (Y vs not)."""
    out = {}
    for t in a:
        x = np.array([c in a[t] for c in cats])
        y = np.array([c in b[t] for c in cats])
        po = float((x == y).mean())
        pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
        out[t] = round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0
    return out


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


res = {}
if args.check_old:
    bad = 0
    for r in rows:
        spec = {t["id"]: t for t in json.load(open(f"data/tasks/{r['scene']}_abstract.json"))["tasks"]}
        ids = {i for v in spec[r["task_id"]]["answers"].values() for i in v}
        objs = [o for o in objects(r["scene"]) if o["id"] in ids]
        ok = bool(r["stopped_found"] and dist_to(objs, r["end_position"]) <= SUCCESS_RADIUS)
        bad += ok != bool(r["success"])
    print(f"old key reproduces logged success: {len(rows) - bad}/{len(rows)} episodes")
    sys.exit(0 if bad == 0 else 1)

key = read_key()
for r in rows:
    objs = [o for o in objects(r["scene"]) if o["category"] in key.get(r["task_id"], set())]
    r["n_answers"] = len(objs)
    r["success_new"] = bool(r["stopped_found"] and dist_to(objs, r["end_position"]) <= SUCCESS_RADIUS)

variants = sorted({r["variant"] for r in rows})
by = {(r["scene"], r["task_id"], r["seed"], r["variant"]): r for r in rows}
res["key"] = args.key
res["answer_categories"] = {t: sorted(v) for t, v in key.items()}
res["episodes_without_any_answer"] = sum(r["n_answers"] == 0 for r in rows)
res["success"] = {v: f"{sum(r['success_new'] for r in rows if r['variant'] == v)}/"
                     f"{sum(r['variant'] == v for r in rows)}" for v in variants}
res["paired"] = {}
for a, b in [("ours+llm", "ours"), ("ours", "paper"), ("ours+llm+fit", "ours+llm")]:
    pairs = [(by[k[:3] + (a,)]["success_new"], by[k]["success_new"]) for k in by if k[3] == b and k[:3] + (a,) in by]
    wa = sum(x and not y for x, y in pairs)
    wb = sum(y and not x for x, y in pairs)
    res["paired"][f"{a} vs {b}"] = {"n": len(pairs), "diff_pts": round(100 * (wa - wb) / max(len(pairs), 1), 1),
                                    "wins": wa, "losses": wb, "mcnemar_p": float(f"{mcnemar(wa, wb):.2e}")}
if args.key in ("both", "either"):
    cats = sorted({o["category"] for s in {r["scene"] for r in rows} for o in objects(s)})
    res["kappa_A_vs_B"] = kappa(one("A"), one("B"), cats)
os.makedirs(args.out, exist_ok=True)
json.dump(res, open(os.path.join(args.out, f"rescored_{args.key}.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "answer_categories"}, indent=1))
