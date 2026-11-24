"""Slide-sized plots of the reproduction (outputs/repro/repro.json): CPU only.

  python scripts/repro_plots.py -> outputs/plots/repro_table6.png, outputs/plots/repro_fig15.png

repro_table6: peak GPU memory per submap setting, ours vs the paper's Table 6 (left), and how many Gaussians stay on the
  GPU over the trajectory (right; the peak follows this number, the map itself is only ~2.5 GB between frames).
repro_fig15: collision-check time vs number of Gaussians (the paper's Fig. 15), all Gaussians vs only those within r*.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from make_plots import INK, INK2, plt, save  # noqa: E402

R = json.load(open("outputs/repro/repro.json"))
t6, paper = R["table6"], R["paper"]["table6_gb"]
K = ["2m", "5m", "none"]
LAB = {"2m": "2 m submaps", "5m": "5 m submaps", "none": "no submaps"}
C = {"ours": "#2a78d6", "paper": "#c9ced8"}
CK = {"2m": "#2a78d6", "5m": "#1baf7a", "none": "#eb6834"}

plt.rcParams.update({"font.size": 13})
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})
x = np.arange(len(K))
ax[0].bar(x - 0.2, [paper[k] for k in K], 0.38, color=C["paper"], label="paper (Table 6, its trajectory)")
ax[0].bar(x + 0.2, [t6[k]["peak_alloc_gb"] for k in K], 0.38, color=C["ours"], label="ours (00824, 1,063 frames)")
for i, k in enumerate(K):
    ax[0].text(i - 0.2, paper[k] + 0.3, f"{paper[k]:.1f}", ha="center", fontsize=11, color=INK2)
    ax[0].text(i + 0.2, t6[k]["peak_alloc_gb"] + 0.3, f"{t6[k]['peak_alloc_gb']:.1f}", ha="center", fontsize=11, color=INK)
ax[0].axhline(20, color="#c0353f", ls=":", lw=1.5)
ax[0].text(-0.45, 18.8, "robot GPU: 20 GB", color="#c0353f", fontsize=11)
ax[0].set_xticks(x, [LAB[k] for k in K])
ax[0].set_ylabel("peak GPU memory (GB)")
ax[0].set_ylim(0, 27)
ax[0].legend(frameon=False, fontsize=10, loc="upper right", ncol=1)
ax[0].set_title("Peak memory: same ordering as the paper", loc="left", fontsize=13, color=INK)
for k in K:
    tr = t6[k]["gaussians_local_trace"]
    ax[1].plot(np.arange(len(tr)) * 10, np.array(tr) / 1e6, color=CK[k], lw=2, label=LAB[k] + " (on GPU)")
tt = t6["2m"]["gaussians_total_trace"]
ax[1].plot(np.arange(len(tt)) * 10, np.array(tt) / 1e6, color=INK, ls="--", lw=1.5, label="whole map (2 m)")
ax[1].set_xlabel("frame")
ax[1].set_ylabel("Gaussians (millions)")
ax[1].legend(frameon=False, fontsize=10, loc="upper left")
ax[1].set_title("Submaps keep the GPU part of the map small", loc="left", fontsize=13, color=INK)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "repro_table6.png")

f15 = [r for r in R["fig15"] if r.get("ms_all")]
fig, ax = plt.subplots(figsize=(7, 4.6))
n = [r["gaussians"] for r in f15]
ax.loglog(n, [r["ms_all"] for r in f15], "o-", color="#eb6834", lw=2, ms=7, label="check all Gaussians (paper's Fig. 15)")
ax.loglog(n, [r["ms_r*"] for r in f15], "s--", color="#2a78d6", lw=2, ms=6, label="first keep only those within r* (Eq. 4)")
ax.axhline(1000, color=INK2, ls=":", lw=1.2)
ax.text(1.1e5, 1150, "1 s = the robot's planning period (1 Hz)", fontsize=10, color=INK2)
ax.set_xlabel("Gaussians in the map")
ax.set_ylabel("time per path check (ms)")
ax.legend(frameon=False, fontsize=10, loc="lower right")
ax.set_title("Collision check: linear, 1.3 s at 10 million", loc="left", fontsize=13, color=INK)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "repro_fig15.png")
