"""Watch the agent live in a browser, then get its numbers and graphs.

LIVE (needs the GPU; run on the cluster through hpc/live.sh, which also opens the SSH tunnel and the browser):
  python scripts/live.py --scene 00824-Dd4bFSTQ8gi --task rest --rule ours+llm --seed 1
    --task  a task id from data/tasks/<scene>_abstract.json (rest, wash, cold, meal, toilet, cook, work, warm),
            a labelled object category ("sofa", "toilet", ...), or any phrase (no success scoring then)
    --rule  paper | ours | ours+llm | ours+llm+fit   (+llm uses the stored LLM words, or --words "bed,couch,chair";
            +fit uses only the words the 1.5B model scored as a good fit, data/tasks/*_decomposed_fit.json)
  Open http://localhost:8765 : every frame as it is produced (camera | CLIP heatmap | what LLaVA's answer rests on |
  top-down map | live graph), a status panel (step, mode, distance to the nearest answer, CLIP, last LLaVA P(yes)) and
  the event log. At the end the page and the console show the metrics, and the graphs are written to --out.

REPLAY (no GPU, works on a laptop): any finished episode, with the same results page and graphs
  python scripts/live.py --replay outputs/part2/step4/00824-Dd4bFSTQ8gi_rest_s0_ours+llm.json

Outputs in --out/<episode>/ : video.mp4, final.jpg, result.json, results.md, timeline.png (distance, CLIP, LLaVA P(yes) over time), llava.png
(every LLaVA question: image | where it looked | what its answer rests on). Metrics and their sources are the same as every report (Anderson
2018 success/SPL, ATLAS Table 3 competitive ratio, ATLAS Table 6 memory).
"""
import argparse
import glob
import html
import io
import json
import os
import re
import shutil
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--scene", default="00824-Dd4bFSTQ8gi")
p.add_argument("--task", default="rest")
p.add_argument("--rule", default="ours+llm", choices=["paper", "ours", "ours+llm", "paper+llm", "ours+llm+fit"])
p.add_argument("--words", default=None, help="comma-separated object words for +llm (default: the stored LLM words)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--start-offset", type=int, default=10)
p.add_argument("--steps", type=int, default=400)
p.add_argument("--port", type=int, default=8765)
p.add_argument("--host", default="0.0.0.0")
p.add_argument("--out", default="outputs/live")
p.add_argument("--pca", default="models/pca_habitat_24.pt")
p.add_argument("--slow", type=float, default=0.0, help="extra seconds per frame, to watch more comfortably")
p.add_argument("--replay", default=None, help="episode .json from any run: show it without a GPU")
p.add_argument("--keep-open", type=int, default=3600, help="seconds to keep the page up after the episode ends")
args = p.parse_args()

STATE = {"title": "", "status": {}, "log": [], "done": False, "results_html": "", "frame": None, "video": None}
LOCK = threading.Lock()
NEW = threading.Condition(LOCK)


def log(msg):
    print("   ", msg, flush=True)
    with LOCK:
        STATE["log"].append(msg)
        STATE["log"] = STATE["log"][-200:]


# --- web page --------------------------------------------------------------------------------------------------------
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>ATLAS live</title><style>
:root{--bg:#0f1420;--panel:#171d2b;--ink:#e8ecf4;--muted:#8a93a6;--ours:#2a78d6;--paper:#eb6834;--ok:#1d9a55;--bad:#c0353f}
body{margin:0;background:var(--bg);color:var(--ink);font:14px system-ui,sans-serif}
header{padding:10px 18px;font-weight:600;font-size:17px;border-bottom:1px solid #263047}
main{display:grid;grid-template-columns:minmax(0,960px) minmax(280px,1fr);gap:16px;padding:16px}
.view img,.view video{width:100%;border-radius:8px;background:#000;display:block}
.card{background:var(--panel);border-radius:8px;padding:12px 14px;margin-bottom:12px}
.card h3{margin:0 0 8px;font-size:13px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
table{border-collapse:collapse;width:100%}td{padding:3px 4px;border-bottom:1px solid #263047}td.v{text-align:right;font-variant-numeric:tabular-nums}
#log{font:12px ui-monospace,monospace;max-height:340px;overflow:auto;white-space:pre-wrap;color:#c6cde0}
.ok{color:#4fd18b}.bad{color:#ff7a7a}.figs img{width:100%;border-radius:6px;margin-top:8px;background:#fff}
.legend{color:var(--muted);font-size:12px;line-height:1.45}
@media(max-width:900px){main{grid-template-columns:1fr}}
</style></head><body><header id="title">ATLAS live</header><main>
<div><div class="view" id="view">__VIEW__</div>
<div class="card legend">Top row: camera · CLIP heatmap (blue → red = matches the task words) · what LLaVA's answer rests on
(magenta box = the crop it was asked about). Map: grey floor, dots = 3D map by relevance, blue line = path, red arrow =
robot, ★ yellow explore / green relevant / magenta checking, × rejected, cyan ◆ = real answers (display only). Graph:
white = distance to nearest answer, cyan = CLIP top score, green = answer in view, magenta dots = LLaVA P(yes).</div>
<div id="results"></div></div>
<div><div class="card"><h3>Status</h3><table id="status"></table></div>
<div class="card"><h3>Events</h3><div id="log"></div></div></div></main>
<script>
async function tick(){
  try{const r=await fetch('status.json',{cache:'no-store'});const s=await r.json();
  document.getElementById('title').textContent=s.title;
  document.getElementById('status').innerHTML=Object.entries(s.status).map(([k,v])=>`<tr><td>${k}</td><td class="v">${v}</td></tr>`).join('');
  const L=document.getElementById('log');const atEnd=L.scrollTop+L.clientHeight>=L.scrollHeight-20;
  L.textContent=s.log.join('\\n');if(atEnd)L.scrollTop=L.scrollHeight;
  if(s.done&&!document.getElementById('results').dataset.set){document.getElementById('results').innerHTML=s.results_html;document.getElementById('results').dataset.set=1}
  }catch(e){}
  setTimeout(tick,500)}
tick();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            view = (f'<video src="files/{os.path.basename(STATE["video"])}" controls autoplay muted></video>'
                    if STATE["video"] else '<img src="stream" alt="live view">')
            self._send(PAGE.replace("__VIEW__", view).encode(), "text/html; charset=utf-8")
        elif path == "/status.json":
            with LOCK:
                s = {k: STATE[k] for k in ("title", "status", "log", "done", "results_html")}
            self._send(json.dumps(s).encode(), "application/json")
        elif path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last = None
            try:
                while True:
                    with NEW:
                        NEW.wait_for(lambda: STATE["frame"] is not last or STATE["done"], timeout=5)
                        jpg, last = STATE["frame"], STATE["frame"]
                    if jpg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                                     + b"\r\n\r\n" + jpg + b"\r\n")
                    if STATE["done"]:
                        time.sleep(1)
            except (BrokenPipeError, ConnectionResetError):
                return
        elif path.startswith("/files/"):
            f = os.path.join(STATE["outdir"], os.path.basename(path[7:]))
            if os.path.isfile(f):
                ext = os.path.splitext(f)[1].lower()
                ctype = {".png": "image/png", ".jpg": "image/jpeg", ".mp4": "video/mp4", ".json": "application/json",
                         ".md": "text/plain; charset=utf-8"}.get(ext, "application/octet-stream")
                self._send(open(f, "rb").read(), ctype)
            else:
                self._send(b"not found", "text/plain", 404)
        else:
            self._send(b"not found", "text/plain", 404)


class Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve():
    srv = Server((args.host, args.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    import socket
    print(f"== live page on http://{socket.gethostname()}:{args.port}  (through the tunnel: http://localhost:{args.port})",
          flush=True)
    return srv


# --- results: metrics table + graphs ---------------------------------------------------------------------------------
def results(r, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = r["series"]
    n = len(s["dist"])
    t = np.arange(n)
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    vis = np.array(s["vis"], bool)
    for a in ax:
        for k in np.flatnonzero(vis):
            a.axvspan(k - 0.5, k + 0.5, color="#cdeccd", lw=0)
    d = [np.nan if x is None else x for x in s["dist"]]
    ax[0].plot(t, d, color="#151a24", lw=2, label="distance to nearest answer (m)")
    ax[0].axhline(2.0, color="#1d9a55", ls="--", lw=1, label="2 m success radius")
    ax[0].set_ylabel("metres")
    ax[0].legend(frameon=False, loc="upper right", fontsize=8)
    c = [np.nan if x is None else x for x in s["clip"]]
    ax[1].plot(t, c, color="#2a9fd6", lw=1.2, label="CLIP top score in view")
    if s["vlm"]:
        vs, vp = zip(*s["vlm"])
        ax[1].scatter(vs, vp, color="#d63ad6", s=28, zorder=3, label="LLaVA P(yes)")
    ax[1].axhline(0.5, color="#d63ad6", ls=":", lw=1)
    for a in r["events"]["approaches"]:
        ax[1].axvline(a["step"], color="#a87400", lw=1, alpha=0.6)
    ax[1].set_ylim(0, 1.02)
    ax[1].set_xlabel("step  (green = an answer in view, amber lines = candidate picked)")
    ax[1].legend(frameon=False, loc="upper right", fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{r['task']} · {r.get('variant', r['stop_rule'])} · " +
                 ("SUCCESS" if r.get("success") else "wrong stop" if r.get("false_stop") else "not found"), fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "timeline.png"), dpi=110)
    plt.close(fig)
    # every LLaVA question, as it was asked (image | where | why), from the episode's log folder
    tiles = sorted(glob.glob(os.path.join(outdir, "log", "vlm", "*.jpg")))
    if tiles:
        import imageio.v2 as imageio
        ims = [imageio.imread(f) for f in tiles[:12]]
        fig, axs = plt.subplots(len(ims), 1, figsize=(9, 2.4 * len(ims)))
        for a, im, f in zip(np.atleast_1d(axs), ims, tiles):
            a.imshow(im)
            a.set_axis_off()
            a.set_title(os.path.basename(f).replace(".jpg", "").replace("_", "  "), fontsize=9, loc="left")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "llava.png"), dpi=90)
        plt.close(fig)
    rows = [("result", "SUCCESS" if r.get("success") else ("wrong stop" if r.get("false_stop") else "not found"), "2 m rule, Anderson 2018"),
            ("ended (m from nearest answer)", r.get("end_dist_to_target_m"), ""),
            ("nearest answer", (r.get("nearest_answer") or [None])[0], ""),
            ("steps / path (m)", f"{r['steps']} / {r['path_length_m']}", ""),
            ("shortest possible walk (m)", r.get("shortest_path_m"), "Habitat geodesic"),
            ("SPL", r.get("spl"), "Anderson 2018"),
            ("competitive ratio SP/PL", r.get("path_ratio"), "ATLAS Table 3: 0.59"),
            ("first saw an answer (step)", r.get("first_seen_step"), ""),
            ("CLIP at visible answers", r.get("clip_mean_at_target"), "Part 1 diagnostic"),
            ("LLaVA questions / accuracy", f"{r['vlm_queries']} / {r.get('llava_accuracy')}", "Part 1 diagnostic"),
            ("candidates checked", r["approaches"], ""),
            ("why it ended", r["end_reason"], ""),
            ("peak GPU memory (GB)", r.get("gpu_mem_peak_gb"), "ATLAS Table 6: 9.68 (mapping only)"),
            ("map update (s)", r.get("seconds_per_map_update"), "")]
    md = ["| metric | value | source |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    open(os.path.join(outdir, "results.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    cls = "ok" if r.get("success") else "bad"
    h = ['<div class="card"><h3>Results</h3><table>'] + \
        [f'<tr><td>{html.escape(str(a))}</td><td class="v {cls if i == 0 else ""}">{html.escape(str(b))}</td>'
         f'<td class="legend">{html.escape(c)}</td></tr>' for i, (a, b, c) in enumerate(rows)] + ["</table>"]
    h.append('<div class="figs">' + "".join(f'<img src="files/{f}">' for f in ("timeline.png", "llava.png")
                                           if os.path.exists(os.path.join(outdir, f))) + "</div></div>")
    return "".join(h)


# --- replay (no GPU) -------------------------------------------------------------------------------------------------
if args.replay:
    r = json.load(open(args.replay))
    ep = os.path.splitext(os.path.basename(args.replay))[0]
    outdir = os.path.join(args.out, ep)
    os.makedirs(outdir, exist_ok=True)
    src = os.path.dirname(args.replay)
    for a, b in ((ep + ".mp4", "video.mp4"), (ep + "_final.jpg", "final.jpg")):
        if os.path.exists(os.path.join(src, a)):
            shutil.copy(os.path.join(src, a), os.path.join(outdir, b))
    if os.path.isdir(os.path.join(src, ep + "_log")):
        shutil.copytree(os.path.join(src, ep + "_log"), os.path.join(outdir, "log"), dirs_exist_ok=True)
    STATE.update(outdir=outdir, title=f"REPLAY · {r['task']} · {r.get('variant')} · {r.get('scene')} start {r.get('seed')}",
                 video=os.path.join(outdir, "video.mp4") if os.path.exists(os.path.join(outdir, "video.mp4")) else None)
    for q in r["events"]["vlm"]:
        STATE["log"].append(f"[step {q['step']}] LLaVA P(yes)={q['p_yes']} ({'crop' if q.get('crop') else 'whole image'})"
                            f", answer inside: {q.get('target_in_scope')}")
    for a in r["events"]["approaches"]:
        STATE["log"].append(f"[step {a['step']}] candidate {a.get('dist_to_target_m')} m from an answer -> {a.get('outcome')}")
    STATE["log"].sort(key=lambda x: int(re.search(r"\d+", x).group()))
    STATE["status"] = {"words given": ", ".join(r.get("llm_words") or []) or "the phrase", "steps": r["steps"]}
    STATE["results_html"] = results(r, outdir)
    STATE["done"] = True
    if not STATE["video"]:
        STATE["frame"] = open(os.path.join(outdir, "final.jpg"), "rb").read() if os.path.exists(os.path.join(outdir, "final.jpg")) else None
    serve()
    import webbrowser
    webbrowser.open(f"http://localhost:{args.port}")
    print(f"results in {outdir}; Ctrl+C to stop", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    sys.exit(0)

# --- live (GPU) ------------------------------------------------------------------------------------------------------
import cv2  # noqa: E402
import imageio  # noqa: E402
import torch  # noqa: E402

import atlas_sim  # noqa: E402,F401
from atlas_sim.agent import AtlasAgent  # noqa: E402
from atlas_sim.habitat_env import HabitatEnv  # noqa: E402
from atlas_sim.mapper import AtlasMapper  # noqa: E402
from atlas_sim.metrics import GroundTruth  # noqa: E402
from atlas_sim.vlm import TaskVerifier  # noqa: E402
from core.language_features import LanguageFeaturesManager  # noqa: E402

serve()
STATE["title"] = "loading the house and the models ..."
SD = os.path.join(os.environ["ATLAS_DATA"], "scene_datasets")
if re.match(r"^\d{5}-\w+$", args.scene):
    split = next(sp for sp in ("val", "minival", "train") if os.path.isdir(os.path.join(SD, "hm3d", sp, args.scene)))
    scene = glob.glob(os.path.join(SD, "hm3d", split, args.scene, "*.basis.glb"))[0]
    config = glob.glob(os.path.join(SD, "hm3d", split, f"hm3d_annotated_{split}_basis.scene_dataset_config.json"))[0]
    hm3d = True
else:
    scene, config, hm3d = os.path.join(SD, "habitat-test-scenes", f"{args.scene}.glb"), None, False
labels = os.path.join("data", "targets", f"{args.scene}.json")
tasks_file = os.path.join("data", "tasks", f"{args.scene}_abstract.json")
TASKS = {t["id"]: t for t in json.load(open(tasks_file))["tasks"]} if os.path.exists(tasks_file) else {}
gt, phrase = None, args.task
if args.task in TASKS:                                   # abstract task with frozen answers
    phrase = TASKS[args.task]["task"]
    ids = [i for v in TASKS[args.task]["answers"].values() for i in v]
    gt = GroundTruth(labels, phrase, ids=ids) if ids else None
elif os.path.exists(labels) and args.task in json.load(open(labels)):   # a labelled object category
    gt = GroundTruth(labels, args.task)
decomp = None
if "+llm" in args.rule:
    if args.words:
        decomp = {phrase: {"words": [w.strip() for w in args.words.split(",") if w.strip()], "drop": []}}
    else:
        for f in glob.glob("data/tasks/*_decomposed_fit.json" if args.rule.endswith("+fit") else "data/tasks/*_decomposed.json"):
            for x in json.load(open(f))["tasks"].values():
                if x["task"] == phrase:
                    decomp = {phrase: {"words": x["words"], "drop": x.get("drop", [])}}
        if decomp is None:
            sys.exit(f"no stored LLM words for '{phrase}': pass --words \"a,b,c\"")
log(f"task: {phrase}" + (f"  -> words {decomp[phrase]['words']}" if decomp else "") +
    ("" if gt else "  (no labelled answers: no success scoring)"))

env = HabitatEnv(scene, seed=0, dataset_config=config, semantic=hm3d)
lfm = LanguageFeaturesManager(feature_mode="pca", clip_dim=512, pca_dim=24, data_path=args.pca, region_rel_th=0.3)
verifier = TaskVerifier()
v = {"paper": (False, False, "paper"), "ours": (True, True, "ours"), "ours+llm": (True, True, "ours"),
     "paper+llm": (False, False, "paper"), "ours+llm+fit": (True, True, "ours")}[args.rule]
env.rng = np.random.default_rng(args.seed)
env.sim.pathfinder.seed(args.seed + args.start_offset)        # the same starts as every Part 2 report
env.reset_good()
ep = f"{args.scene}_{args.task.replace(' ', '_')}_s{args.seed}_{args.rule}"
outdir = os.path.join(args.out, ep)
os.makedirs(outdir, exist_ok=True)
STATE["outdir"] = outdir
torch.cuda.reset_peak_memory_stats()
mapper = AtlasMapper(env.intrinsics, env.width, env.height, pca_path=args.pca, contrastive=v[0], lfm=lfm)
agent = AtlasAgent(env, mapper, verifier, stop_rule=v[2], crop_verify=v[1], gt=gt, max_steps=args.steps,
                   log_dir=os.path.join(outdir, "log"), log=log, decomposition=decomp)
STATE["title"] = f"LIVE · {phrase} · {args.rule} · {args.scene} start {args.seed}"
t0 = time.time()
with imageio.get_writer(os.path.join(outdir, "video.mp4"), fps=12, codec="libx264", quality=8, macro_block_size=8) as vid:
    for k, frame in enumerate(agent.run(phrase)):
        vid.append_data(frame)
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        s = agent.series
        last_q = agent.events["vlm"][-1] if agent.events["vlm"] else None
        status = {"step": f"{k} / {args.steps}", "mode": agent.mode, "words given": agent.check_phrase,
                  "distance to nearest answer (m)": s["dist"][-1] if s["dist"] and s["dist"][-1] is not None else "–",
                  "answer in view": "yes" if s["vis"] and s["vis"][-1] else "no",
                  "CLIP top score": s["clip"][-1] if s["clip"] and s["clip"][-1] is not None else "–",
                  "LLaVA questions": len(agent.events["vlm"]),
                  "last LLaVA P(yes)": f"{last_q['p_yes']} (step {last_q['step']})" if last_q else "–",
                  "candidates checked / rejected": f"{len(agent.events['approaches'])} / {len(agent.rejected)}",
                  "elapsed (s)": round(time.time() - t0)}
        with NEW:
            STATE["frame"], STATE["status"] = jpg.tobytes(), status
            NEW.notify_all()
        if k % 25 == 0:
            print(f"[step {k}] mode {agent.mode}  dist {status['distance to nearest answer (m)']}  "
                  f"CLIP {status['CLIP top score']}  LLaVA {status['last LLaVA P(yes)']}", flush=True)
        if args.slow:
            time.sleep(args.slow)
imageio.imwrite(os.path.join(outdir, "final.jpg"), frame)
r = agent.result
r.update(scene=args.scene, seed=args.seed, variant=args.rule, task_id=args.task, episode=ep,
         llm_words=decomp[phrase]["words"] if decomp else None)
if gt is not None and r.get("end_position") is not None:
    r["nearest_answer"] = list(gt.nearest(r["end_position"][:2]))
else:
    for k in ("success", "false_stop", "end_dist_to_target_m", "spl", "path_ratio", "shortest_path_m"):
        r.setdefault(k, None)
json.dump(r, open(os.path.join(outdir, "result.json"), "w"), indent=1)
env.close()
html_res = results(r, outdir)
with NEW:
    STATE.update(done=True, results_html=html_res)
    NEW.notify_all()
log(f"episode finished: {r['end_reason']}; results and graphs in {outdir}")
print(f"== live done; page stays up {args.keep_open} s (Ctrl+C to stop)", flush=True)
try:
    time.sleep(args.keep_open)
except KeyboardInterrupt:
    pass
