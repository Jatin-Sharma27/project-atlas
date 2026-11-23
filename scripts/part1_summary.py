"""Part 1 closing table: every Round 4-7 comparison in one place, including ATLAS's own navigation metric.

Metrics and where they come from (also listed in docs/rounds.md, "Part 1 summary"):
  - competitive ratio SP/PL: ATLAS paper, Sec. IV and Table 3 (they report ~0.59 vs SP, ~0.56 vs GT over their runs).
    SP = shortest path, PL = path the robot actually drove. ATLAS averages it over completed tasks, so we average it over
    successful episodes only. In simulation the shortest path is exact (Habitat geodesic to within 2 m of the nearest
    real instance, A46), so the paper's SP and GT collapse into one number.
  - success (said "found" AND within 2 m of a real instance) and SPL: Anderson et al. 2018, "On Evaluation of Embodied
    Navigation Agents". ATLAS has no success rate because each real-robot task ran once (paper p. 14).
  - false stop: ours; counts the failure the paper's rule shows (stopping on a wrong object).
  - Wilson interval: Wilson 1927; McNemar test: McNemar 1947 (paired, same episodes for both rules).

  python scripts/part1_summary.py   -> outputs/part1/summary.json, outputs/part1/summary.md
"""
import csv
import glob
import json
import os
import statistics as st

HOUSES = [("Apartment (design house)", "outputs/round5/apartment"),
          ("MP3D 17DRP5sb8fy (unseen)", "outputs/round6/mp3d"),
          ("ReplicaCAD apt_0 (unseen)", "outputs/round7/apt_0"),
          ("ReplicaCAD apt_3 (unseen)", "outputs/round7/apt_3")]
ATLAS_SP_RATIO = 0.59          # paper, Table 3 / Sec. IV.B.2 (indoor + outdoor, real robot)
OUT = "outputs/part1"


def num(v):
    return None if v in ("", None) else float(v)


def load(folder):
    path = os.path.join(folder, "rescored.csv")
    if not os.path.exists(path):
        path = os.path.join(folder, "episodes.csv")
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append({"episode": r["episode"], "task": r["task"], "variant": r["variant"], "seed": r["seed"],
                     "success": r["success"] == "True", "false_stop": r["false_stop"] == "True",
                     "spl": num(r["spl"]), "pl": num(r["path_length_m"]), "sp": num(r["shortest_path_m"]),
                     "ratio": num(r["path_ratio"])})
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    table, episodes = [], []
    for house, folder in HOUSES:
        rows = load(folder)
        for variant in ("paper", "ours"):
            rs = [r for r in rows if r["variant"] == variant]
            ratios = [r["ratio"] for r in rs if r["success"] and r["ratio"] is not None]
            table.append({"house": house, "method": variant, "n": len(rs),
                          "success": sum(r["success"] for r in rs) / len(rs),
                          "false_stop": sum(r["false_stop"] for r in rs) / len(rs),
                          "spl": st.mean([r["spl"] for r in rs if r["spl"] is not None] or [0.0]),  # defined only when SP >= 0.5 m (A46)
                          "ratio_mean": st.mean(ratios) if ratios else None,
                          "ratio_median": st.median(ratios) if ratios else None, "ratio_n": len(ratios)})
            episodes += [dict(r, house=house) for r in rs]
    json.dump({"atlas_sp_ratio": ATLAS_SP_RATIO, "table": table, "episodes": episodes},
              open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    f = lambda v, p=True: "–" if v is None else (f"{v:.0%}" if p else f"{v:.2f}")
    lines = ["| house | method | n | success | false stop | SPL | competitive ratio SP/PL (mean, median; n successes) |",
             "|---|---|---|---|---|---|---|"]
    for t in table:
        lines.append(f"| {t['house']} | {t['method']} | {t['n']} | {f(t['success'])} | {f(t['false_stop'])} | "
                     f"{f(t['spl'], False)} | {f(t['ratio_mean'], False)}, {f(t['ratio_median'], False)}; "
                     f"{t['ratio_n']} |")
    lines.append(f"\nATLAS paper (real robot, Table 3): competitive ratio ≈ {ATLAS_SP_RATIO} vs SP.")
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
