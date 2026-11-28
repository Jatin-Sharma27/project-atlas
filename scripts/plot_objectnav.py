"""Figure for the official HM3D ObjectNav v2 runs: success rate per planner and stop rule (Wilson 95% CI), and why
episodes ended. Reads outputs/objectnav_report/report.json (scripts/report_objectnav.py).

  python scripts/plot_objectnav.py   -> outputs/plots/objectnav.png (and docs/presentation/talk/img/objectnav.png)
"""
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# same tokens as scripts/make_plots.py
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"ours": "#2a78d6", "paper": "#eb6834"}
NAME = {"ours": "Ours", "paper": "Paper's rule (ATLAS's check_termination)"}
PLANNER = {"navmesh": "Habitat path follower", "atlas": "ATLAS's own planner"}
OUTCOMES = [("success", "success", "#1baf7a"),
            ("stopped, within 1 m of a view point", "stopped < 1 m, not 0.1 m", "#9ccfb9"),
            ("stopped at the wrong place", "stopped at the wrong place", "#c0353f"),
            ("out of steps", "out of steps (500)", "#8a8985"),
            ("gave up (not found)", "gave up (nothing left to explore)", "#c9c8c3")]
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold"})


def main():
    rep = json.load(open("outputs/objectnav_report/report.json"))
    arms, paired = rep["arms"], rep["paired"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.35]})

    # left: success rate
    a = ax[0]
    for i, pl in enumerate(PLANNER):
        for j, rule in enumerate(("paper", "ours")):
            k = f"{pl}/{rule}"
            if k not in arms:
                continue
            x = i + (j - 0.5) * 0.38
            sr, (lo, hi) = arms[k]["sr"], arms[k]["sr_wilson95"]
            a.bar(x, sr, width=0.36, color=COL[rule], edgecolor=SURFACE, linewidth=2, zorder=3,
                  label=NAME[rule] if i == 0 else None)
            a.plot([x, x], [lo, hi], color=INK, lw=1.2, zorder=4)
            a.text(x, hi + 0.015, f"{sr:.0%}\n{arms[k]['success']}/{arms[k]['episodes']}", ha="center",
                   va="bottom", fontsize=8.5, color=INK2)
        c = paired.get(f"{pl}: ours vs paper")
        if c:
            a.text(i, -0.2, f"ours − paper: {100 * c['diff']:+.0f} pts\n[{100 * c['ci95_house_bootstrap'][0]:+.0f}, "
                            f"{100 * c['ci95_house_bootstrap'][1]:+.0f}], p = {c['mcnemar_p']:.2g}",
                   ha="center", va="top", fontsize=8.5, color=INK2, transform=a.get_xaxis_transform())
    a.set_xticks(range(len(PLANNER)), list(PLANNER.values()))
    a.set_ylabel("official success (stop ≤ 0.1 m from a view point)")
    a.set_ylim(0, max(arms[k]["sr_wilson95"][1] for k in arms) + 0.22)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.grid(axis="y", color=GRID, zorder=0)
    a.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=1)
    a.set_title("Success rate (95% Wilson interval)")

    # right: outcomes, stacked horizontal bars (share of episodes)
    a = ax[1]
    keys = [f"{pl}/{rule}" for pl in PLANNER for rule in ("paper", "ours") if f"{pl}/{rule}" in arms]
    for y, k in enumerate(keys):
        n, left = arms[k]["episodes"], 0.0
        for key, lab, col in OUTCOMES:
            v = arms[k]["outcomes"].get(key, 0) / n
            if v:
                a.barh(y, v, left=left, color=col, edgecolor=SURFACE, linewidth=2, height=0.7,
                       label=lab if y == 0 or lab not in a.get_legend_handles_labels()[1] else None)
                if v >= 0.07:
                    a.text(left + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=8,
                           color="#ffffff" if col in ("#1baf7a", "#c0353f", "#8a8985") else INK)
                left += v
    a.set_yticks(range(len(keys)), [f"{PLANNER[k.split('/')[0]]}\n{'ours' if k.endswith('ours') else 'paper'}"
                                    for k in keys], fontsize=9)
    a.invert_yaxis()
    a.set_xlim(0, 1)
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    a.set_title("How episodes ended")
    for b in ax:
        for sp in ("top", "right"):
            b.spines[sp].set_visible(False)
    n_eps = sum(arms[k]["episodes"] for k in arms)
    part = [f"{PLANNER[k.split('/')[0]]} {arms[k]['houses']} of 8 houses" for k in arms if arms[k]["houses"] < 8]
    fig.suptitle(f"Official HM3D ObjectNav v2 (val): 8 single-floor houses, {n_eps} runs, LLaVA-OV 0.5B 4-bit"
                 + (f"\n(interim: {sorted(set(part))[0]})" if part else ""),
                 fontweight="bold")
    fig.tight_layout()
    os.makedirs("outputs/plots", exist_ok=True)
    fig.savefig("outputs/plots/objectnav.png", dpi=130)
    shutil.copy("outputs/plots/objectnav.png", "docs/presentation/talk/img/objectnav.png")
    print("wrote outputs/plots/objectnav.png")


if __name__ == "__main__":
    main()
