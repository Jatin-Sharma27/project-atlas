"""Would a 7B checker have changed any stop decision? (Round 6, A53)

The agent is deterministic until its checker decides something different, so an episode run with 7B follows the
0.5B episode exactly up to the first look where the two models' accept/reject decisions differ. Using the replayed
7B answers on the very images the 0.5B agent saw (outputs/round6/vlm_replay.csv), this replays the stop rule
(1st look < 0.3 -> reject; else 2nd look, accept if mean P(yes) > 0.5) with both models and reports, per episode,
the first decision that flips and whether that candidate was really the object (gt_object).

Also checks the replay against the 8 live 7B episodes that finished (replayed vs live 7B P(yes) on the same step).

  python scripts/counterfactual_7b.py
"""
import collections
import csv
import json
import os

import numpy as np

CSV = "outputs/round6/vlm_replay.csv"
MARGIN = 0.1     # replayed P(yes) drifts from live by ~0.04 median (logged images carry JPEG + inpainted crop box)


def decisions(looks):
    """looks: [(step, p, gt_object)] in order -> [(steps, decision, gt_object, margin to the nearest threshold)]"""
    out, cur = [], []
    for step, p, gt in looks:
        cur.append((step, p, gt))
        if len(cur) == 1 and p < 0.3:
            out.append(([step], "reject", gt, 0.3 - p)); cur = []
        elif len(cur) == 2:
            mean = np.mean([c[1] for c in cur])
            out.append(([c[0] for c in cur], "accept" if mean > 0.5 else "reject", cur[0][2],
                        min(abs(mean - 0.5), cur[0][1] - 0.3)))
            cur = []
    return out


def main():
    rows = [r for r in csv.DictReader(open(CSV)) if r["form"] == "asked"]
    by = collections.defaultdict(dict)                  # (group, episode) -> {model: [(step, p, gt)]}
    for r in rows:
        by[(r["group"], r["episode"], r["variant"])].setdefault(r["model"], []).append(
            (int(r["step"]), float(r["p"]), r["gt_object"] == "1"))
    report = []
    for (group, ep, variant), m in sorted(by.items()):
        if variant != "ours" or "0.5b" not in m or "7b" not in m:
            continue
        # the 0.5B decisions use the answers the agent actually got (p_logged), not the replay
        logged = sorted((int(r["step"]), float(r["p_logged"]), r["gt_object"] == "1") for r in rows
                        if r["model"] == "0.5b" and r["episode"] == ep and r["group"] == group and r["p_logged"])
        d05 = decisions(logged)
        p7 = {step: p for step, p, _ in m["7b"]}
        flip, exact = None, True
        for steps, dec, gt, _ in d05:      # 7B judged on the same looks the 0.5B agent took
            if any(s not in p7 for s in steps):
                exact = False
                break
            got = decisions([(s, p7[s], gt) for s in steps])
            if not got:                    # 0.5B rejected at look 1, 7B would take a 2nd look we never saw
                flip = {"steps": steps, "0.5b": dec, "7b": "2nd look (unseen)", "really_object": gt,
                        "7b_margin": round(float(p7[steps[0]] - 0.3), 3)}
                break
            b = got[0]
            if b[1] != dec:
                flip = {"steps": steps, "0.5b": dec, "7b": b[1], "really_object": gt, "7b_margin": round(float(b[3]), 3)}
                break
            if len(b[0]) != len(steps):    # same decision, one look fewer: path shifts by one turn from here on
                exact = False
                break
        verdict = ("same" if exact else "same (then 1 turn shift)") if flip is None else (
            "borderline" if flip["7b_margin"] < MARGIN else
            "unknown (7B looks twice)" if flip["7b"].startswith("2nd") else
            "7B better" if (flip["7b"] == "accept") == flip["really_object"] else "7B worse")
        report.append({"group": group, "episode": ep, "decisions": len(d05), "first_flip": flip, "verdict": verdict})
    cnt = collections.Counter((r["group"], r["verdict"]) for r in report)
    for r in report:
        if r["verdict"] != "same":
            print(f"  {r['group']:20s} {r['episode']:40s} {r['verdict']:9s} {r['first_flip']}")
    print("\nper group:", {f"{g}: {v}": n for (g, v), n in sorted(cnt.items())})

    # replay vs live 7B (same step, same image) on the episodes that finished live
    diffs = []
    for r in rows:
        if r["model"] != "7b" or r["group"] != "round6/mp3d":
            continue
        live = f"outputs/round6/mp3d_7b/{r['episode']}.json"
        if os.path.exists(live):
            ev = {e["step"]: e["p_yes"] for e in json.load(open(live))["events"]["vlm"]}
            if int(r["step"]) in ev:
                diffs.append(abs(ev[int(r["step"])] - float(r["p"])))
    if diffs:
        print(f"replayed vs live 7B P(yes): n={len(diffs)}, median |diff| {np.median(diffs):.3f}, max {max(diffs):.3f}")
    json.dump({"episodes": report, "counts": {f"{g}|{v}": n for (g, v), n in cnt.items()},
               "replay_vs_live_median_abs_diff": float(np.median(diffs)) if diffs else None},
              open("outputs/round6/counterfactual_7b.json", "w"), indent=1)


if __name__ == "__main__":
    main()
