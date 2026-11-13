"""Re-score finished episodes against corrected ground truth (A50: the Round 5 MP3D boxes had invalid sizes).

Ground truth never drives the agent (it only scores it), and the shortest path / visibility use object centres, which
were right; so success, false stop, miss, end distance and SPL can be recomputed exactly from what each episode saved
(end position, whether it stopped as 'found', path length, shortest path). Writes <dir>/rescored.csv and
<dir>/summary_rescored.json and prints old -> new.

  python scripts/rescore.py outputs/round5/mp3d --labels data/targets/17DRP5sb8fy.json
  python scripts/rescore.py outputs/round6/mp3d --labels data/targets/17DRP5sb8fy.json       --old-labels data/targets/17DRP5sb8fy_round6.json        (A54: sofa relabel)
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas_sim.metrics import SUCCESS_RADIUS, GroundTruth  # noqa: E402


def rescore(ep, gt, sp_stale=False):
    d = gt.dist_xy(ep["end_position"][:2])
    found = bool(ep["stopped_found"])
    success = found and d <= SUCCESS_RADIUS
    sp, pl = ep.get("shortest_path_m"), ep.get("path_length_m") or 0.0
    # sp_stale: the task gained an instance after the run (A54), so the saved shortest path may be too long -> no SPL
    spl_ok = not sp_stale and sp is not None and np.isfinite(sp) and sp >= 0.5
    return {"end_dist_to_target_m": round(d, 2), "success": success, "false_stop": found and not success,
            "miss": not found,
            "spl": round(success * sp / max(pl, sp), 3) if spl_ok else None,
            "path_ratio": round(min(1.0, sp / pl), 3) if spl_ok and success and pl > 0 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--old-labels", help="labels the episodes ran with; tasks whose instances changed get SPL = None")
    args = ap.parse_args()
    stale = {}                                          # task -> instances changed since the run?

    def is_stale(task):
        if args.old_labels and task not in stale:
            stale[task] = GroundTruth(args.labels, task).pts.tolist() != GroundTruth(args.old_labels, task).pts.tolist()
            if stale[task]:
                print(f"  labels changed for '{task}': SPL not reported (saved shortest path is stale)")
        return stale.get(task, False)
    gts = {}
    for d in args.dirs:
        rows = []
        sp_fixed = {}                                   # shortest paths recomputed after a label change
        if os.path.exists(os.path.join(d, "shortest_paths.json")):
            sp_fixed = json.load(open(os.path.join(d, "shortest_paths.json")))
        for path in sorted(glob.glob(os.path.join(d, "*.json"))):
            if os.path.basename(path).startswith("summary"):
                continue
            ep = json.load(open(path))
            if "end_position" not in ep:
                continue
            gt = gts.setdefault(ep["task"], GroundTruth(args.labels, ep["task"]))
            if ep.get("episode") in sp_fixed:
                ep["shortest_path_m"] = sp_fixed[ep["episode"]]
            new = rescore(ep, gt, sp_stale=is_stale(ep["task"]) and ep.get("episode") not in sp_fixed)
            base = os.path.basename(path)[:-5]          # sequence runs (reuse_s0_1.json) carry no episode/variant
            row = {"episode": ep.get("episode", base), "task": ep["task"],
                   "variant": ep.get("variant") or base.split("_")[0], "seed": ep.get("seed", base.split("_")[1]),
                   "stopped_found": ep["stopped_found"], "path_length_m": ep["path_length_m"],
                   "shortest_path_m": ep.get("shortest_path_m"),
                   **{f"old_{k}": ep.get(k) for k in new}, **new}
            rows.append(row)
            if (row["old_success"], row["old_false_stop"]) != (row["success"], row["false_stop"]):
                print(f"  {row['episode']}: success {row['old_success']} -> {row['success']}, end distance "
                      f"{row['old_end_dist_to_target_m']} -> {row['end_dist_to_target_m']} m")
        with open(os.path.join(d, "rescored.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        summary = {}
        for v in sorted({r["variant"] for r in rows}):
            rs = [r for r in rows if r["variant"] == v]
            m = lambda k: (round(float(np.mean([r[k] for r in rs if r[k] is not None])), 3)
                           if any(r[k] is not None for r in rs) else None)
            summary[v] = {"episodes": len(rs), **{k: m(k) for k in ["success", "false_stop", "miss", "spl",
                                                                       "path_ratio", "end_dist_to_target_m"]},
                          "old": {k: m("old_" + k) for k in ["success", "false_stop", "miss", "spl"]}}
        json.dump(summary, open(os.path.join(d, "summary_rescored.json"), "w"), indent=1)
        print(d, json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
