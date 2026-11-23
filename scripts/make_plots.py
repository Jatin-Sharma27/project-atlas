"""Figures for the report / slides from the evaluation outputs (runs locally, CPU only).

  python scripts/make_plots.py            -> outputs/plots/*.png

Colours follow the entity (method), never its rank, and are the same in every figure:
ours = blue, paper = orange, ours w/o contrastive = aqua, ours w/o crop = yellow (validated categorical slots 1-4).
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "outputs/plots"
os.makedirs(OUT, exist_ok=True)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"ours": "#2a78d6", "paper": "#eb6834", "ours-nocontrast": "#1baf7a", "ours-nocrop": "#eda100",
       "ours-7b": "#e87ba4"}            # slot 5 (magenta) = anything using the 7B checker
NAME = {"ours": "Ours", "paper": "Paper's rule", "ours-nocontrast": "Ours w/o contrastive",
        "ours-nocrop": "Ours w/o crop check", "ours-7b": "Ours + LLaVA 7B"}
ORDER = ["paper", "ours", "ours-nocontrast", "ours-nocrop", "ours-7b"]
MODEL_COL = {"0.5b": COL["ours"], "7b": COL["ours-7b"]}
MODEL_NAME = {"0.5b": "LLaVA-OV 0.5B (paper's)", "7b": "LLaVA-OV 7B"}
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False})


def load(folder):
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        if os.path.basename(f) in ("summary.json", "segmentation.json"):
            continue
        r = json.load(open(f))
        if "task" not in r:
            continue
        r["variant"] = r.get("variant") or r.get("stop_rule")
        rows.append(r)
    # outcomes re-scored after a label fix (scripts/rescore.py: A50, A52, A54) replace the ones saved at run time
    path = os.path.join(folder, "rescored.csv")
    if os.path.exists(path):
        import csv
        fixed = {x["episode"]: x for x in csv.DictReader(open(path))}
        conv = lambda v: None if v == "" else (v == "True") if v in ("True", "False") else float(v)
        for r in rows:
            x = fixed.get(r.get("episode"))
            if x:
                r.update({k: conv(x[k]) for k in ("success", "false_stop", "miss", "spl", "path_ratio",
                                                  "end_dist_to_target_m")})
    return rows


def rate(rows, key):
    xs = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(xs)) if xs else np.nan


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


def bars(ax, groups, variants, values, fmt="{:.0%}", ylim=(0, 1), label_all=True):
    """Grouped bars: one group per metric/target, one bar per variant; 2px surface gaps between bars."""
    n = len(variants)
    w = 0.8 / n
    for i, v in enumerate(variants):
        xs = np.arange(len(groups)) + (i - (n - 1) / 2) * w
        ys = values[v]
        ax.bar(xs, ys, width=w * 0.92, color=COL[v], label=NAME[v], edgecolor=SURFACE, linewidth=2, zorder=3)
        if label_all:
            for x, y in zip(xs, ys):
                if not np.isnan(y):
                    ax.text(x, y + (ylim[1] - ylim[0]) * 0.015, fmt.format(y), ha="center", va="bottom",
                            fontsize=8.5, color=INK2)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylim(*ylim)


# --- 1. Outcomes per method (success / false stop / miss / SPL), per scene ---------------------------------
def fig_outcomes(scenes):
    cols = min(2, len(scenes))
    nrow = (len(scenes) + cols - 1) // cols
    fig, axes = plt.subplots(nrow, cols, figsize=(6.4 * cols, 4.2 * nrow), squeeze=False)
    for ax in axes.flat[len(scenes):]:
        ax.set_visible(False)
    for ax, (title, rows) in zip(axes.flat, scenes):
        vs = [v for v in ORDER if any(r["variant"] == v for r in rows)]
        groups = ["Success", "False stop", "Miss", "SPL"]
        vals = {v: [rate([r for r in rows if r["variant"] == v], k) for k in ("success", "false_stop", "miss", "spl")]
                for v in vs}
        bars(ax, groups, vs, vals)
        n = len([r for r in rows if r["variant"] == vs[0]])
        for i, v in enumerate(vs):                     # Wilson 95% interval on the success bars
            ok = [r["success"] for r in rows if r["variant"] == v]
            lo, hi = wilson(sum(ok), len(ok))
            x = (i - (len(vs) - 1) / 2) * 0.8 / len(vs)
            ax.plot([x, x], [lo, hi], color=INK, linewidth=1.2, zorder=4, solid_capstyle="butt")
            ax.texts[i * len(groups)].set_y(hi + 0.015)      # move the success value label above the interval
        ax.set_title(f"{title}\n{n} episodes per method", loc="left", linespacing=1.4)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    handles = {}
    for ax in axes.flat[:len(scenes)]:
        ax.set_ylim(0, 1.08)
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(bottom=0.2 / nrow, hspace=0.45)
    fig.text(0.01, -0.03 if nrow == 1 else -0.015, "black line on the Success bars: 95% interval (Wilson)", fontsize=8.5,
             color=INK2)
    save(fig, "outcomes.png")


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


# --- 1b. How sure are we? Paired difference in success, ours minus the paper's rule, per house -------------------
def pfmt(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def fig_effects(path="outputs/stats/stats.json"):
    if not os.path.exists(path):
        return
    st = json.load(open(path))
    label = {"apartment": "Apartment (used to design the rule)", "mp3d_17DRP": "MP3D house (unseen)",
             "replicacad_apt_0": "ReplicaCAD layout A (unseen)", "replicacad_apt_3": "ReplicaCAD layout B (unseen)"}
    rows = [(label.get(k, k), v["paired"]["ours_vs_paper"], False) for k, v in st.items()
            if k not in ("pooled", "pooled_unseen") and "ours_vs_paper" in v["paired"]]
    for key, name in (("pooled_unseen", "All unseen houses"), ("pooled", "All houses")):
        if "ours_vs_paper" in st.get(key, {}):
            rows.append((name, st[key]["ours_vs_paper"], True))
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(rows) + 1.3))
    ys = np.arange(len(rows))[::-1]
    for y, (name, c, pooled) in zip(ys, rows):
        ax.plot(c["ci95"], [y, y], color=COL["ours"], linewidth=2.5 if pooled else 1.6, zorder=3,
                solid_capstyle="round")
        ax.plot(c["diff"], y, "D" if pooled else "o", color=COL["ours"], markersize=10 if pooled else 8, zorder=4,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(1.02, y, f"{c['diff']:+.0%}  [{c['ci95'][0]:+.0%}, {c['ci95'][1]:+.0%}]   p {pfmt(c['mcnemar_p'])}"
                f"   n = {c['n_pairs']}", va="center", fontsize=9, color=INK2, transform=ax.get_yaxis_transform())
    ax.axvline(0, color=INK2, linewidth=1, zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    for t, (_, _, pooled) in zip(ax.get_yticklabels(), rows):
        t.set_fontweight("bold" if pooled else "normal")
    ax.set_xlim(-0.5, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("success: ours minus paper's rule (same episodes); line = 95% interval, cluster bootstrap")
    ax.grid(axis="y", visible=False)
    ax.set_title("How sure are we? Gain in success from our stop rule", loc="left")
    save(fig, "effects.png")


# --- 2. Success per target ---------------------------------------------------------------------------------
def fig_per_target(rows, title, name):
    vs = [v for v in ORDER if any(r["variant"] == v for r in rows)]
    targets = sorted({r["task"] for r in rows})
    vals = {v: [rate([r for r in rows if r["variant"] == v and r["task"] == t], "success") for t in targets] for v in vs}
    fig, ax = plt.subplots(figsize=(1.6 * len(targets) + 3, 4))
    bars(ax, targets, vs, vals)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"{title}: success rate per target", loc="left", pad=14)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, name)


# --- 3. Labelled segmentation benchmark ----------------------------------------------------------------------
def fig_segmentation(path):
    if not os.path.exists(path):
        return
    seg = json.load(open(path))
    res = seg["results"]
    order = ["full-512", "PCA released (COCO, paper)", "PCA refit-24 (ours)", "PCA refit-48 (ours)"]
    cols = {"full-512": "#8a8985", "PCA released (COCO, paper)": COL["paper"], "PCA refit-24 (ours)": COL["ours"],
            "PCA refit-48 (ours)": "#6250d6"}
    labels = {"full-512": "Full 512 (no compression)", "PCA released (COCO, paper)": "Paper's PCA-24 (COCO)",
              "PCA refit-24 (ours)": "Our PCA-24", "PCA refit-48 (ours)": "Our PCA-48"}
    metrics = ["mIoU", "mAcc", "F-mIoU", "pixel_acc"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    w = 0.8 / len(order)
    for i, k in enumerate(order):
        xs = np.arange(len(metrics)) + (i - 1.5) * w
        ys = [res[k][m] for m in metrics]
        ax.bar(xs, ys, width=w * 0.92, color=cols[k], label=labels[k], edgecolor=SURFACE, linewidth=2, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.008, f"{y:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(["mIoU", "mean acc.", "freq.-weighted IoU", "pixel acc."])
    ax.set_title(f"Open-vocabulary segmentation on a labelled, unseen house (MP3D, {seg['views']} views, "
                 f"{len(seg['vocabulary'])} classes)", loc="left")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, max(res["full-512"][m] for m in metrics) * 1.25)
    save(fig, "segmentation.png")


# --- 4. LLaVA: does P(yes) separate "target there" from "not there"? ----------------------------------------
def roc(scores, labels):
    s, y = np.asarray(scores), np.asarray(labels, bool)
    if y.all() or (~y).all():
        return None
    th = np.r_[np.inf, np.sort(np.unique(s))[::-1], -np.inf]
    tpr = [((s >= t) & y).sum() / y.sum() for t in th]
    fpr = [((s >= t) & ~y).sum() / (~y).sum() for t in th]
    return np.array(fpr), np.array(tpr), float(getattr(np, "trapezoid", getattr(np, "trapz", None))(tpr, fpr))


def fig_llava(rows):
    groups = {"Whole image (paper's rule)": [q for r in rows if r["variant"] == "paper" for q in r["events"]["vlm"]],
              "Crop around candidate (ours)": [q for r in rows if r["variant"] == "ours" for q in r["events"]["vlm"]]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (title, qs) in zip(axes[:2], groups.items()):
        pos = [q["p_yes"] for q in qs if q["target_in_scope"]]
        neg = [q["p_yes"] for q in qs if not q["target_in_scope"]]
        bins = np.linspace(0, 1, 11)
        ax.hist([neg, pos], bins=bins, color=["#8a8985", COL["ours"] if "ours" in title else COL["paper"]],
                label=[f"target NOT there (n={len(neg)})", f"target there (n={len(pos)})"], edgecolor=SURFACE,
                linewidth=1.5, zorder=3)
        ax.axvline(0.5, color=INK2, linestyle="--", linewidth=1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("LLaVA P(yes)")
        ax.set_ylabel("questions")
        ax.legend(fontsize=9)
    ax = axes[2]
    for title, qs in groups.items():
        r = roc([q["p_yes"] for q in qs], [q["target_in_scope"] for q in qs])
        if r:
            fpr, tpr, auc = r
            c = COL["ours"] if "ours" in title else COL["paper"]
            ax.plot(fpr, tpr, color=c, linewidth=2, label=f"{title.split(' (')[0]}: AUC {auc:.2f}")
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
    ax.set_title("How well P(yes) separates them (ROC)", loc="left")
    ax.set_xlabel("false-positive rate")
    ax.set_ylabel("true-positive rate")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "llava_calibration.png")


# --- 5. CLIP as a detector: top score in view vs "target really in view" -----------------------------------------
def fig_clip(rows):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for v, label in (("paper", "tv-vs-background (paper)"), ("ours", "contrastive (ours)")):
        s, y = [], []
        for r in rows:
            if r["variant"] != v or "series" not in r:
                continue
            last = None
            for c, vis in zip(r["series"]["clip"], r["series"]["vis"]):
                if c is not None and c != last:            # one sample per map update
                    s.append(c)
                    y.append(vis)
                last = c
        res = roc(s, y)
        if res:
            fpr, tpr, auc = res
            ax.plot(fpr, tpr, color=COL[v], linewidth=2, label=f"{label}: AUC {auc:.2f}")
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
    ax.set_title("CLIP's top score as a 'target in view' detector", loc="left")
    ax.set_xlabel("false-positive rate")
    ax.set_ylabel("true-positive rate")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "clip_detector.png")


# --- 6. Sim-to-real noise -----------------------------------------------------------------------------------
def fig_noise(levels):
    have = [(n, rows) for n, rows in levels if rows]
    if len(have) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(have))
    for key, label, c, m in (("success", "Success", COL["ours"], "o"), ("false_stop", "False stop", COL["paper"], "s"),
                             ("miss", "Miss", "#8a8985", "^")):
        ys = [rate(rows, key) for _, rows in have]
        ax.plot(x, ys, color=c, linewidth=2, marker=m, markersize=8, label=label)
        ax.annotate(f"{ys[-1]:.0%}", (x[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in have])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Our rule under realistic depth + pose noise (apartment)", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.06, 0.5))
    save(fig, "noise.png")


# --- 7. One map, many tasks ---------------------------------------------------------------------------------
def fig_sequence(folder):
    path = os.path.join(folder, "sequence.csv")
    if not os.path.exists(path):
        return
    import csv
    rows = list(csv.DictReader(open(path)))
    tasks = []
    for r in rows:
        if r["task"] not in tasks:
            tasks.append(r["task"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, label in ((axes[0], "steps", "steps to finish"), (axes[1], "path_length_m", "metres walked")):
        for i, (cond, c) in enumerate((("scratch", "#8a8985"), ("reuse", COL["ours"]))):
            ys = [np.mean([float(r[key]) for r in rows if r["condition"] == cond and r["task"] == t]) for t in tasks]
            xs = np.arange(len(tasks)) + (i - 0.5) * 0.38
            ax.bar(xs, ys, width=0.36, color=c, edgecolor=SURFACE, linewidth=2, zorder=3,
                   label="from scratch" if cond == "scratch" else "reusing the map")
            for x, y in zip(xs, ys):
                ax.text(x, y, f"{y:.0f}" if key == "steps" else f"{y:.1f}", ha="center", va="bottom", fontsize=8.5,
                        color=INK2)
        ax.set_xticks(np.arange(len(tasks)))
        ax.set_xticklabels([f"{i + 1}. {t}" for i, t in enumerate(tasks)])
        ax.set_title(label, loc="left")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "sequence.png")


# --- 9. Round 6: same questions, bigger checker (offline replay) ---------------------------------------------
def replay_rows(path):
    import csv
    if not os.path.exists(path):
        return []
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["p"] = float(r["p"])
        r["gt"] = None if r["gt_object"] == "" else r["gt_object"] == "1"
    return rows


def replay_stats(rows):
    """Per (model, form): n, AUC, accuracy at 0.5, false-yes rate, false-no rate, best threshold + its accuracy."""
    out = {}
    for m in sorted({r["model"] for r in rows}):
        for form in ("asked-crop", "asked-whole", "whole"):
            sel = [r for r in rows if r["model"] == m and r["gt"] is not None and
                   (r["form"] == "whole" if form == "whole" else
                    (r["form"] == "asked" and (r["variant"] == "paper") == (form == "asked-whole")))]
            if len(sel) < 5:
                continue
            p, y = np.array([r["p"] for r in sel]), np.array([r["gt"] for r in sel])
            rc = roc(p, y)
            ths = np.linspace(0.05, 0.95, 19)
            accs = [((p >= t) == y).mean() for t in ths]
            out[(m, form)] = {"n": len(sel), "positives": int(y.sum()), "auc": rc[2] if rc else np.nan,
                              "acc@0.5": float(((p >= 0.5) == y).mean()),
                              "false_yes": float(((p >= 0.5) & ~y).sum() / max((~y).sum(), 1)),
                              "false_no": float(((p < 0.5) & y).sum() / max(y.sum(), 1)),
                              "best_th": float(ths[int(np.argmax(accs))]), "best_acc": float(max(accs)),
                              "mean_p_pos": float(p[y].mean()) if y.any() else np.nan,
                              "mean_p_neg": float(p[~y].mean()) if (~y).any() else np.nan}
    return out


def fig_replay(path="outputs/round6/vlm_replay.csv"):
    rows = replay_rows(path)
    if not rows:
        return None
    stats = replay_stats(rows)
    models = [m for m in ("0.5b", "7b") if any(k[0] == m for k in stats)]
    forms = [("asked-crop", "Crop around candidate\n(ours: the stop decision)"),
             ("whole", "Same moment, whole image"),
             ("asked-whole", "Whole image\n(paper's rule)")]
    forms = [f for f in forms if any((m, f[0]) in stats for m in models)]
    fig, axes = plt.subplots(1, len(forms) + 1, figsize=(4.6 * (len(forms) + 1), 4.2))
    for ax, (form, title) in zip(axes, forms):
        for m in models:
            sel = [r for r in rows if r["model"] == m and r["gt"] is not None and
                   (r["form"] == "whole" if form == "whole" else
                    (r["form"] == "asked" and (r["variant"] == "paper") == (form == "asked-whole")))]
            rc = roc([r["p"] for r in sel], [r["gt"] for r in sel])
            if rc:
                ax.plot(rc[0], rc[1], color=MODEL_COL[m], linewidth=2, label=f"{MODEL_NAME[m]}: AUC {rc[2]:.2f}")
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
        n = stats.get((models[0], form), {}).get("n", 0)
        ax.set_title(f"{title} (n={n})", loc="left", fontsize=11)
        ax.set_xlabel("false-positive rate")
        ax.legend(loc="lower right", fontsize=8.5)
    axes[0].set_ylabel("true-positive rate")
    ax = axes[-1]                                     # accuracy at the 0.5 threshold, per form and model
    short = {"asked-crop": "Crop\n(ours)", "whole": "Whole image\n(same moment)", "asked-whole": "Whole image\n(paper)"}
    labels = [short[f] for f, _ in forms]
    w = 0.38
    for i, m in enumerate(models):
        ys = [stats.get((m, f), {}).get("acc@0.5", np.nan) for f, _ in forms]
        xs = np.arange(len(forms)) + (i - 0.5) * w
        ax.bar(xs, ys, width=w * 0.92, color=MODEL_COL[m], label=MODEL_NAME[m], edgecolor=SURFACE, linewidth=2, zorder=3)
        for x, y in zip(xs, ys):
            if not np.isnan(y):
                ax.text(x, y + 0.015, f"{y:.0%}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(np.arange(len(forms)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.25)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Correct answers at the 0.5 threshold", loc="left", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.5, ncol=2, frameon=False)
    save(fig, "vlm_replay.png")
    return stats


def fig_counterfactual(path="outputs/round6/counterfactual_7b.json"):
    """Would 7B have changed any stop decision? Counts over every logged 'ours' episode (A53)."""
    if not os.path.exists(path):
        return
    eps = json.load(open(path))["episodes"]
    order = [("same", "Same decisions throughout"), ("same (then 1 turn shift)", "Same decisions (1 look fewer)"),
             ("borderline", "Flip within 0.1 of a threshold"), ("unknown (7B looks twice)", "7B wants a 2nd look (unseen)"),
             ("7B better", "Clear flip: 7B right"), ("7B worse", "Clear flip: 7B wrong")]
    order = [(k, l) for k, l in order if any(e["verdict"] == k for e in eps)]
    ys = [sum(e["verdict"] == k for e in eps) for k, _ in order]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(order) + 1.2))
    pos = np.arange(len(order))[::-1]
    ax.barh(pos, ys, height=0.6, color=COL["ours-7b"], edgecolor=SURFACE, linewidth=2, zorder=3)
    for p, y in zip(pos, ys):
        ax.text(y + 0.4, p, str(y), va="center", fontsize=10, color=INK2)
    ax.set_yticks(pos)
    ax.set_yticklabels([l for _, l in order])
    ax.set_xlim(0, max(ys) * 1.12)
    ax.set_xlabel("episodes")
    ax.set_title(f"Swapping LLaVA 0.5B for 7B: first decision that changes ({len(eps)} episodes)", loc="left",
                 fontsize=11)
    save(fig, "counterfactual_7b.png")


# --- 8. Timelines: distance to the real target over an episode ------------------------------------------------
def fig_timelines(rows, target="tv"):
    sel = [r for r in rows if r["task"] == target and r["variant"] in ("paper", "ours") and "series" in r]
    seeds = sorted({r["seed"] for r in sel})
    if not seeds:
        return
    fig, axes = plt.subplots(1, len(seeds), figsize=(5 * len(seeds), 3.4), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], seeds):
        for r in sel:
            if r["seed"] != s:
                continue
            d = r["series"]["dist"]
            ax.plot(range(len(d)), d, color=COL[r["variant"]], linewidth=2, label=NAME[r["variant"]])
            end = "found" if r["success"] else ("FALSE STOP" if r["false_stop"] else "not found")
            ax.annotate(end, (len(d) - 1, d[-1]), xytext=(4, 4), textcoords="offset points", fontsize=8.5, color=INK2)
        ax.axhline(2.0, color=INK2, linestyle="--", linewidth=1)
        ax.set_title(f"find {target}, start {s}", loc="left")
        ax.set_xlabel("step")
    axes[0][0].set_ylabel("distance to the real target (m)")
    axes[0][0].text(0, 2.05, "2 m success radius", fontsize=8, color=INK2, va="bottom")
    axes[0][-1].legend(loc="upper right", fontsize=9)
    save(fig, f"timeline_{target}.png")


# --- 9. ATLAS's own navigation metric: competitive ratio SP/PL (paper Table 3) ---------------------------------
def fig_competitive_ratio(path="outputs/part1/summary.json"):
    """One dot per successful episode whose start was > 0.5 m (path) from the 2 m goal zone; the ratio is undefined
    when the robot starts already next to the target (SP ~ 0), so those successes are counted under the dots."""
    if not os.path.exists(path):
        return
    s = json.load(open(path))
    houses = list(dict.fromkeys(e["house"] for e in s["episodes"]))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, h in enumerate(houses):
        for j, v in enumerate(("paper", "ours")):
            eps = [e for e in s["episodes"] if e["house"] == h and e["variant"] == v and e["success"]]
            rs = [e["ratio"] for e in eps if e["ratio"] is not None]
            x = i + (j - 0.5) * 0.34
            ax.scatter(x + rng.uniform(-0.06, 0.06, len(rs)), rs, s=46, color=COL[v], edgecolor=SURFACE,
                       linewidth=1.5, zorder=3, label=NAME[v] if i == 0 else None)
            if rs:
                ax.plot([x - 0.12, x + 0.12], [np.mean(rs)] * 2, color=INK, linewidth=2.2, zorder=4)
            ax.text(x, 0.02, f"{len(rs)} of {len(eps)}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.axhline(s["atlas_sp_ratio"], color=INK2, linestyle="--", linewidth=1, zorder=2)
    ax.text(len(houses) - 0.5, s["atlas_sp_ratio"] + 0.02, "ATLAS paper, real robot (Table 3): 0.59",
            ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(houses)))
    ax.set_xticklabels([h.replace(" (", "\n(") for h in houses], fontsize=9)
    ax.set_xlim(-0.6, len(houses) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("competitive ratio SP / PL\n(1 = drove the shortest path)")
    ax.set_title("ATLAS's own metric on our runs: how direct was the path in each successful episode?", loc="left",
                 pad=28)
    ax.legend(loc="lower left", fontsize=9, ncol=2, bbox_to_anchor=(0, 1.0))
    fig.text(0.01, -0.06, "Dots = successful episodes (2 m rule); bar = mean. 'k of n' under each group: k successes "
             "had a defined ratio (shown at the bottom), the rest began already within reach of the target (shortest path < 0.5 m).",
             fontsize=8.5, color=INK2)
    save(fig, "competitive_ratio.png")


if __name__ == "__main__":
    fig_competitive_ratio()
    apt = load("outputs/round5/apartment") or load("outputs/round4/eval")
    # MP3D: the Round 6 re-run with corrected ground truth (Round 5 MP3D labels were wrong, A50)
    mp3d = load("outputs/round6/mp3d")
    mp3d_7b = load("outputs/round6/mp3d_7b")
    for r in mp3d_7b:
        r["variant"] = "ours-7b"
    # the live 7B run only finished 8/18 episodes (GPU memory, A53), all on the hardest targets: it is compared on
    # matched episodes in the text and through the counterfactual figure, not as a bar next to 18-episode averages
    r7 = [(f"ReplicaCAD layout {n} (exact labels)", load(f"outputs/round7/{d}")) for n, d in (("A", "apt_0"), ("B", "apt_3"))]
    scenes = [(t, r) for t, r in [("Apartment (hand labels)", apt), ("Unseen MP3D house (dataset labels)", mp3d)] + r7
              if r]
    if scenes:
        fig_outcomes(scenes)
    if apt:
        fig_per_target(apt, "Apartment", "per_target_apartment.png")
        fig_timelines(apt, "tv")
    if mp3d:
        fig_per_target(mp3d, "Unseen MP3D house", "per_target_mp3d.png")
    r7rows = [r for _, rs in r7 for r in rs]
    if r7rows:
        fig_per_target(r7rows, "ReplicaCAD (both layouts)", "per_target_replicacad.png")
    fig_effects()
    allrows = apt + mp3d
    if allrows:
        fig_llava(allrows)
        fig_clip(allrows)
    fig_segmentation("outputs/round5/segmentation/segmentation.json")
    fig_noise([("no noise", [r for r in apt if r["variant"] == "ours"]),
               ("medium", load("outputs/round5/noise_medium")), ("high", load("outputs/round5/noise_high"))])
    fig_sequence("outputs/round5/sequence")
    fig_counterfactual()
    stats = fig_replay()
    if stats:
        for k, v in stats.items():
            print("replay", k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
