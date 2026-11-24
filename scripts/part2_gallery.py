"""Part 2 results browser: one local HTML page with every report, graph, video and heatmap.

  python scripts/part2_gallery.py   -> outputs/part2/index.html (open it in a browser; links are relative)

Per step / house: the report (metrics with their sources), its plots, and a table of every episode with outcome,
video (camera | CLIP heatmap | LLaVA evidence | map | live graph), final frame, a timeline graph (distance to the nearest
answer, CLIP top score, LLaVA P(yes), answer-in-view bands; made here from the episode log) and every LLaVA question as
it was asked (image | where it looked | what its answer rests on, from <episode>_log/vlm/).
"""
import glob
import html
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "outputs/part2"
SECTIONS = [  # (title, folder(s) of episodes, report.md, plots)
    ("Step 0 · reproduction of the paper's numbers, 00824", [], "outputs/repro/report.md", "repro_*"),
    ("Step 1 · concrete words, 00824", ["outputs/part2/step1"], "outputs/part2/step1/report.md", "part2_step1_*"),
    ("Step 3 · abstract phrase, unchanged agent, 00824", ["outputs/part2/step3"], "outputs/part2/step3/report.md", "part2_step3_*"),
    ("Step 4 · LLM words, 00824", ["outputs/part2/step4"], "outputs/part2/step4/report.md", "part2_step4_*"),
    ("More houses · 7 single-floor HM3D scenes", sorted(glob.glob("outputs/part2/scenes/0*-*")),
     "outputs/part2/scenes/report.md", "part2_scenes_*"),
    ("New direction · drop words a 1.5B model scores as a poor fit (episodes are in the house sections above)", [],
     "outputs/part2/fit/report.md", "part2_fit_*"),
    ("Task-fit scores of robot-sized LLMs (offline, CPU)", [], "outputs/part2/taskfit/report.md", "none"),
]
NAME = {"paper": "paper's rule", "ours": "ours", "paper+llm": "paper + words", "ours+llm": "ours + words",
        "ours+llm+fit": "ours + fit words (1.5B)"}


def timeline(r, path):
    s = r["series"]
    n = len(s["dist"])
    fig, ax = plt.subplots(figsize=(6, 2.2))
    for k in np.flatnonzero(np.array(s["vis"], bool)):
        ax.axvspan(k - 0.5, k + 0.5, color="#cdeccd", lw=0)
    d = np.array([np.nan if x is None else x for x in s["dist"]], float)
    dm = np.nanmax(d) if np.isfinite(d).any() else 1
    ax.plot(np.arange(n), d / max(dm, 1e-6), color="#151a24", lw=1.6, label=f"distance (÷{dm:.1f} m)")
    ax.plot(np.arange(n), [np.nan if x is None else x for x in s["clip"]], color="#2a9fd6", lw=1, label="CLIP top")
    if s["vlm"]:
        a, b = zip(*s["vlm"])
        ax.scatter(a, b, color="#d63ad6", s=14, zorder=3, label="LLaVA P(yes)")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, max(n - 1, 1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=3)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def rel(p):
    return os.path.relpath(p, OUT).replace("\\", "/")


css = """body{font:14px system-ui,sans-serif;margin:0;background:#f7f8fb;color:#151a24}
header{background:#0f1420;color:#fff;padding:16px 24px}h1{margin:0;font-size:22px}
main{padding:12px 24px;max-width:1400px}h2{margin-top:36px;border-bottom:2px solid #2450b8;padding-bottom:4px}
.plots img{max-width:48%;margin:6px;background:#fff;border:1px solid #d9dee8;border-radius:6px}
table{border-collapse:collapse;width:100%;background:#fff;font-size:13px}td,th{border-bottom:1px solid #e3e6ee;padding:5px 6px;
text-align:left;vertical-align:top}th{background:#eef1f8}.ok{color:#1d9a55;font-weight:600}.bad{color:#c0353f;font-weight:600}
.mid{color:#a87400;font-weight:600}img.tl{width:300px}img.fr{width:160px}details{margin:4px 0}details img{max-width:100%}
pre{white-space:pre-wrap;background:#fff;border:1px solid #d9dee8;padding:10px;border-radius:6px;font-size:12px;max-height:420px;overflow:auto}
nav a{color:#9fc0ff;margin-right:14px}"""
H = [f"<!doctype html><html><head><meta charset='utf-8'><title>ATLAS Part 2 results</title><style>{css}</style></head><body>",
     "<header><h1>ATLAS in Habitat · Part 2 results browser</h1><nav>" +
     "".join(f"<a href='#s{i}'>{html.escape(t)}</a>" for i, (t, *_) in enumerate(SECTIONS)) + "</nav></header><main>",
     "<p>Every number's source is listed in the report blocks. Videos: camera | CLIP heatmap | what LLaVA's answer rests on "
     "(magenta box = the crop it was asked about) | top-down map | live graph. Timeline: green = an answer in view, black = "
     "distance to the nearest answer (scaled), blue = CLIP's top score, magenta = LLaVA P(yes).</p>"]
n_ep = 0
for i, (title, folders, report, plots) in enumerate(SECTIONS):
    H.append(f"<h2 id='s{i}'>{html.escape(title)}</h2>")
    if os.path.exists(report):
        H.append(f"<details open><summary>Report (metrics, sources, paired tests)</summary><pre>"
                 f"{html.escape(open(report, encoding='utf-8').read())}</pre></details>")
    H.append("<div class='plots'>" + "".join(f"<a href='{rel(p)}'><img src='{rel(p)}'></a>"
                                              for p in sorted(glob.glob(f"outputs/plots/{plots}.png"))) + "</div>")
    H.append("<table><tr><th>episode</th><th>outcome</th><th>words given</th><th>timeline</th><th>final frame</th>"
             "<th>LLaVA questions (heatmaps)</th></tr>")
    for folder in folders:
        for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
            try:
                r = json.load(open(f))
            except Exception:
                continue
            if "series" not in r:
                continue
            ep = os.path.splitext(os.path.basename(f))[0]
            tl = os.path.join(folder, ep + "_timeline.png")
            if not os.path.exists(tl):
                timeline(r, tl)
            n_ep += 1
            cls, out = (("ok", "success") if r.get("success") else ("bad", "wrong stop") if r.get("false_stop")
                        else ("mid", "out of steps"))
            vid = os.path.join(folder, ep + ".mp4")
            fin = os.path.join(folder, ep + "_final.jpg")
            q = sorted(glob.glob(os.path.join(folder, ep + "_log", "vlm", "*.jpg")))
            H.append(f"<tr><td><b>{html.escape(r['task'])}</b><br>{r.get('scene', '')[:5]} · start {r.get('seed')} · "
                     f"{NAME.get(r.get('variant'), r.get('variant'))}" +
                     (f"<br><a href='{rel(vid)}'>▶ video</a>" if os.path.exists(vid) else "") +
                     f"</td><td class='{cls}'>{out}<br><span style='font-weight:400;color:#5b6475'>{r.get('end_dist_to_target_m')} m · "
                     f"{r['steps']} steps · SPL {r.get('spl')}<br>{html.escape(r['end_reason'])}</span></td>"
                     f"<td>{html.escape(', '.join(r.get('llm_words') or []) or 'the phrase')}</td>"
                     f"<td><img class='tl' src='{rel(tl)}'></td>"
                     f"<td>{f'<a href={chr(39)}{rel(fin)}{chr(39)}><img class=fr src={chr(39)}{rel(fin)}{chr(39)}></a>' if os.path.exists(fin) else ''}</td>"
                     f"<td>{len(q)} questions" + (f"<details><summary>show</summary>" + "".join(
                         f"<div>{html.escape(os.path.basename(x))}<br><img src='{rel(x)}' loading='lazy'></div>" for x in q) +
                                                  "</details>" if q else "") + "</td></tr>")
    H.append("</table>")
H.append(f"<p>{n_ep} episodes.</p></main></body></html>")
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write("\n".join(H))
print(f"{n_ep} episodes -> {OUT}/index.html")
