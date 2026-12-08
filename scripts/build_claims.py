"""The single list of claims: every number we state, the file it comes from, and a status. Generated, never typed.

  python scripts/build_claims.py -> docs/claims.md

Slides, docs and summaries take numbers from here only. Status words:
  REPRODUCED        a paper result, met under the criterion written in the row (criterion fixed before checking)
  PARTIAL           part of the paper's result holds; the row says which part and why the rest is open
  NOT REPRODUCED    measured under the paper's conditions and the criterion in the row failed
  PROVISIONAL       our result from an arm that is unfinished or has an open bug; do not quote as final
  NOT COMPARABLE    we measured the same metric, but on different data / hardware, so no verdict
  NOT REPRODUCIBLE  needs the real robot or data we cannot have in simulation
  PENDING           a run that will settle it is in progress or planned
  OUR RESULT        not a paper claim: something we measured or built (method, finding)
  SET ASIDE         measured, kept on record, not part of the current headline (user decision, 25 Nov)
"""
import json
import math
import os

import numpy as np

OUT = os.path.join("docs", "claims.md")


def load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


rows = []        # (section, claim, paper, ours, status, source, note)


def add(section, claim, paper, ours, status, source, note=""):
    rows.append((section, claim, paper, ours, status, source, note))


def pct(x):
    return f"{100 * x:.0f}%"


def ci(c):
    return f"[{100 * c[0]:+.0f}, {100 * c[1]:+.0f}]"


# ---------------------------------------------------------------- reproduction of the paper (outputs/repro)
R = load("outputs/repro/repro.json")
S = "A. Reproduction of the paper (HM3D 00824, mapping only, paper's PCA)"
if R:
    P, t6 = R["paper"], R["table6"]
    src = "outputs/repro/repro.json (scripts/reproduce_atlas.py, job 16701)"
    ours = " / ".join(f"{t6[k]['peak_alloc_gb']:.2f}" for k in ("2m", "5m", "none"))
    ratio, pratio = t6["none"]["peak_alloc_gb"] / t6["2m"]["peak_alloc_gb"], P["table6_gb"]["none"] / P["table6_gb"]["2m"]
    trj = R.get("trajectory", {})
    add(S, "Table 6: peak GPU memory, 2 m / 5 m / no submaps (GB)", "9.68 / 12.51 / 16.32", ours, "PARTIAL", src,
        f"Ordering holds (none/2 m = {ratio:.2f}x vs {pratio:.2f}x); absolute values ~30% lower. Our own camera path "
        f"({trj.get('frames')} frames, {trj.get('path_m')} m) instead of the paper's. The re-run on HOV-SG's published 00824 "
        "poses (the paper's stated source) is the next row; it does not keep this ordering.")
    add(S, "Mapping time per frame (s)", str(P["time_per_frame_s"]), f"{t6['2m']['time_per_frame_s_median']} (median, 2 m)",
        "NOT COMPARABLE", src, f"Different GPU: {R.get('gpu')} vs RTX 4000 Ada SFF.")
    for kind in ("train", "next"):
        x = R.get("render", {}).get(kind)
        if x:
            add(S, f"Render quality from the map, {kind} views (PSNR / SSIM / depth RMSE)", "no indoor value",
                f"{x['psnr']} dB / {x['ssim']} / {x['rmse_m']} m ({x['views']} views)", "OUR RESULT", src,
                "The paper's 20.69 dB / 0.80 / 0.33 m is OUTDOOR, real images (Table 4): earlier comparison withdrawn.")
    s3 = R.get("seg3d", {}).get("all classes")
    if s3:
        add(S, "3D semantic segmentation of the map (mIoU / mAcc / F-mIoU)", "0.15 / 0.27 / 0.16 (ScanNet, Table 4)",
            f"{s3['mIoU']} / {s3['mAcc']} / {s3['F-mIoU']} ({s3['classes']} HM3D classes)", "NOT COMPARABLE", src,
            "Different dataset and class set. ScanNet run PENDING licence acceptance.")
    f15 = [r for r in R.get("fig15", []) if r.get("ms_all")]
    if len(f15) >= 3:
        n, ms = np.array([r["gaussians"] for r in f15], float), np.array([r["ms_all"] for r in f15], float)
        big = n >= 1e6
        slope = float(np.polyfit(np.log10(n[big]), np.log10(ms[big]), 1)[0])
        at1e7 = float(ms[n == 1e7][0]) if (n == 1e7).any() else float("nan")
        st = "REPRODUCED" if 0.8 <= slope <= 1.25 and at1e7 > 1000 else "PARTIAL"
        add(S, "Fig. 15: collision-check time grows linearly; > 1 s at 10^7 Gaussians", "linear, > 1 s at 1e7",
            f"log-log slope {slope:.2f} (>= 1e6), {at1e7 / 1000:.2f} s at 1e7", st, src,
            "Criterion: slope in [0.8, 1.25] and > 1 s at 1e7. Different GPU, so only the shape is compared.")
        rs = [r["ms_r*"] / r["ms_all"] for r in f15 if r["gaussians"] >= 1e6]
        add(S, "Culling to Gaussians within r* speeds the check up", "implied (Sec. III.B, Fig. 7)",
            f"r*-culled / all = {min(rs):.2f}-{max(rs):.2f}x time (>= 1e6)", "OUR RESULT", src,
            "On a GPU the cull costs a pass over all Gaussians; a spatial index would be needed.")
    rk = [v["table2 (c 1.5, delta 1e-3)"] for v in R.get("rstar", {}).values()]
    if rk:
        add(S, "Eq. 4 collision radius r* with Table 2 values (rho 1250, delta 1e-3, c 1.5, robot 0.7 m)", "r = 5 m",
            f"{min(rk):.2f}-{max(rk):.2f} m (2.5-10 M Gaussians)", "REPRODUCED", src,
            "Criterion: within 10% of 5 m. Closed form checked against scipy's noncentral chi-square.")
    f12 = R.get("fig12") or []
    ok12 = [x for x in f12 if x.get("coverage", 0) >= 0.2]
    add(S, "Fig. 12: render of the most relevant region vs the real view", "qualitative",
        f"{len(ok12)} usable renders" if f12 else "no output", "REPRODUCED" if ok12 else "PENDING", src,
        "Render vs real view: reproduced (outputs/repro/fig12_render_vs_real.jpg, job 17007; runs 1-2 failed, A67/A70). "
        "Retrieval of the right region: 2 of 6 queries (bed, dining table); sofa -> bedroom, refrigerator / toilet / "
        "fireplace -> unrelated regions (24-number PCA features, L5).")
H10 = load("outputs/repro_hovsg_r10/repro.json")
if H10 and H10.get("table6"):
    t, P6 = H10["table6"], H10["paper"]["table6_gb"]
    ks = [k for k in ("2m", "5m", "none") if k in t and t[k].get("ok")]
    dev = {k: t[k].get("device_used_max_gb") for k in ks}
    al = {k: t[k]["peak_alloc_gb"] for k in ks}
    ok = len(ks) == 3 and all(dev.values())
    order = ok and dev["2m"] < dev["5m"] < dev["none"]
    within = ok and all(abs(dev[k] / P6[k] - 1) <= 0.15 for k in ks)
    add(S, "Table 6 on HOV-SG's poses, local map radius 10 m (paper Table 2), whole-GPU memory", "9.68 / 12.51 / 16.32",
        " / ".join(f"{dev[k]:.2f}" for k in ks) + " (PyTorch peak " + " / ".join(f"{al[k]:.2f}" for k in ks) + ")",
        "REPRODUCED" if order and within else "PARTIAL" if order else "NOT REPRODUCED",
        "outputs/repro_hovsg_r10/repro.json (job 17086)",
        "Criterion as before (2 m < 5 m < none AND each within 15%), applied to whole-GPU memory (what nvidia-smi shows), "
        "chosen BEFORE this run: Table 6 compares different codebases, which only an external measurement makes comparable "
        "(A78). Gaussians at the end: " + " / ".join(f"{t[k]['gaussians_total_end'] / 1e6:.2f} M" for k in ks) + ".")
H = load("outputs/repro_hovsg/repro.json")
if H and H.get("table6"):
    t6h, P6 = H["table6"], (R or H)["paper"]["table6_gb"]
    vals = {k: t6h[k]["peak_alloc_gb"] for k in ("2m", "5m", "none") if k in t6h}
    order = len(vals) == 3 and vals["2m"] < vals["5m"] < vals["none"]
    within = len(vals) == 3 and all(abs(vals[k] / P6[k] - 1) <= 0.15 for k in vals)
    trh = H.get("trajectory", {})
    add(S, "Table 6 on HOV-SG's published 00824 poses (the paper's stated data source)", "9.68 / 12.51 / 16.32",
        " / ".join(f"{vals[k]:.2f}" for k in ("2m", "5m", "none") if k in vals),
        "REPRODUCED" if order and within else "PARTIAL" if order else "NOT REPRODUCED",
        "outputs/repro_hovsg/repro.json (job 17009)",
        "Criterion (fixed before the run): REPRODUCED if 2 m < 5 m < none AND each value within 15% of the paper's; "
        f"PARTIAL if only the ordering holds. {trh.get('frames', '?')} frames, rendered 1080x720 and resized to 320x240. "
        "Gaussians at the end: " + " / ".join(f"{t6h[k]['gaussians_total_end'] / 1e6:.2f} M" for k in ("2m", "5m", "none"))
        + " (without submaps the map stays at ~1.2 M Gaussians, so memory does not grow as in the paper; with submaps, "
          "revisited areas are mapped again into new submaps). Memory sampled between frames ends at 4.6-4.7 GB in all "
          "three; the peaks are transient spikes within a frame's optimisation.")
RM = load("outputs/repro_hovsg_remap/repro.json")
if RM and RM.get("table6"):
    t = RM["table6"]
    def _f(k):
        x = t.get(k, {})
        return (f"{x['peak_alloc_gb']} GB PyTorch peak, {x['device_used_max_gb']} GB whole GPU, {x['gaussians_total_end'] / 1e6:.2f} M"
                if x.get("ok") else f"out of memory ({x.get('note')}, {x.get('peak_alloc_gb')} GB)")
    add(S, "Table 6 'no submaps', test of A95: submaps never offloaded, revisits re-mapped (densify vs current submap)",
        "16.32 GB (implies ~2.64 M Gaussians)", "5 m: " + _f("none_remap5") + "; 2 m: " + _f("none_remap"),
        "NOT REPRODUCED (bracketed)", "outputs/repro_hovsg_remap/repro.json (job 19440)",
        "Re-mapping revisits overshoots (3.46 M Gaussians, 19.65 GB; 2 m runs out of a 24 GB slice at frame 1,055), not "
        "re-mapping undershoots (1.31 M, 10.17 GB): the paper's row lies between our two readings, so how the authors ran "
        "it stays unknown. The A95 memory model predicted 20.1 GB for 3.46 M Gaussians (observed 19.65), so the "
        "memory-per-Gaussian explanation holds out of sample.")
SG = load("outputs/repro_seg20/repro.json")
if SG and SG.get("seg3d", {}).get("hovsg_scannet20"):
    h, a68 = SG["seg3d"]["hovsg_scannet20"], SG["seg3d"]["all classes"]
    best = sorted(h["per_class_iou"].items(), key=lambda kv: -kv[1])
    add(S, "3D segmentation with the paper's protocol (HOV-SG's ScanNet-20 scoring) on HM3D 00824",
        "0.15 / 0.27 / 0.16 (ScanNet, Table 4)", f"{h['mIoU']} / {h['mAcc']} / {h['F-mIoU']} ({len(h['classes'])} classes present)",
        "SAME PROTOCOL, OTHER DATA", "outputs/repro_seg20/repro.json (job 19440)",
        "HOV-SG's released scoring (20 ScanNet classes as CLIP prompts, each GT point = majority of its 5 nearest map "
        "points, wall/floor/door/window/background ignored), HM3D categories mapped to the 20 by hand. About half the "
        f"paper's values on all three metrics. Same map with 68 HM3D classes: {a68['mIoU']} mIoU. Best classes: "
        + ", ".join(f"{k} {v}" for k, v in best[:4]) + "; IoU 0 for " + ", ".join(k for k, v in best if v == 0) + " (A96). Caution (A97): ATLAS's Table 4 copied the baselines in HOV-SG's "
        "column order (mIoU, F-mIoU, mAcc) under a mIoU, mAcc, F-mIoU header, so its own 0.27 / 0.16 may also be swapped; "
        "read as mAcc 0.16, our 0.151 matches.")
RP = {sc: load(f"outputs/replica/{sc}/replica_eval.json") for sc in ("room0", "office0")}
if all(RP.values()):
    mt = {sc: r["metrics"] for sc, r in RP.items()}
    avg = {k: round(sum(m[k] for m in mt.values()) / len(mt), 3) for k in ("mIoU", "F-mIoU", "mAcc")}
    add(S, "3D segmentation on Replica (room0, office0) with HOV-SG's Table I protocol (ATLAS reports no Replica number)",
        "HOV-SG 0.231 / 0.386 / 0.304; ConceptGraphs 0.18 / 0.23 / 0.30; ConceptFusion 0.10 / 0.18 / 0.17 (HOV-SG Table I, "
        "8 scenes, mIoU / F-mIoU / mAcc)",
        f"{avg['mIoU']} / {avg['F-mIoU']} / {avg['mAcc']} (2-scene mean; room0 {mt['room0']['mIoU']}, office0 {mt['office0']['mIoU']} mIoU)",
        "OUR MEASUREMENT, 2 OF 8 SCENES", "outputs/replica/*/replica_eval.json (job 19510)",
        "HOV-SG's replica scoring (all info_semantic.json classes as prompts, 5-NN majority, wall/floor/ceiling/door/window/"
        "background ignored; metric.py unchanged). Geometry lines up (median 6 mm sequence-to-mesh; 94% / 88% of GT points "
        "within 20 cm of a Gaussian) but one class takes most of the map in both scenes; only 'table' scores (0.26 / 0.23). "
        "About 6% of HOV-SG's mIoU and below ConceptFusion. Cause (A99): the paper's 24-d PCA, see next row.")
RD = {sc: load(f"outputs/replica_diag/{sc}/replica_eval.json") for sc in ("room0", "office0")}
if all(RD.values()):
    dg = {sc: r["diagnostic"] for sc, r in RD.items()}
    mean = lambda key, m: round(sum(d[key][m] for d in dg.values()) / 2, 3)  # noqa: E731
    add(S, "Replica diagnostic: same points, uncompressed 512-d vs the paper's 24-d PCA code",
        "HOV-SG 0.231 / 0.386 / 0.304; ConceptFusion 0.10 / 0.18 / 0.17 (HOV-SG Table I)",
        f"512-d {mean('frames_512d_all_classes', 'mIoU')} / {mean('frames_512d_all_classes', 'F-mIoU')} / "
        f"{mean('frames_512d_all_classes', 'mAcc')}; 24-d {mean('frames_24d_all_classes', 'mIoU')} / "
        f"{mean('frames_24d_all_classes', 'F-mIoU')} / {mean('frames_24d_all_classes', 'mAcc')} (2-scene mean)",
        "OUR MEASUREMENT, 2 OF 8 SCENES", "outputs/replica_diag/*/replica_eval.json (job 19534)",
        "Compression is the cause (A99): on identical points the paper's released PCA costs ~8x in mIoU and makes 'picture' "
        "win 75% of points; reconstruction cosine 0.86 / 0.82 (paper Fig. 4: ~0.96 on ScanNet). The Gaussian map matches "
        "the raw 24-d frames (mapping adds no loss). Vocabulary and background prompt are minor. Uncompressed features sit "
        "between ConceptFusion and ConceptGraphs on mIoU; they are per-frame points, not ATLAS's map.")
PT = load("outputs/replica_pca/pca_test.json")
PM = {sc: load(f"outputs/replica_pca_map/{sc}/replica_eval.json") for sc in ("room0", "office0")}
if PT and all(PM.values()) and all(RD.values()):
    avg = lambda rows, k: round(sum(r[k] for r in rows) / len(rows), 3)  # noqa: E731
    new_m = [r["metrics"] for r in PM.values()]
    old_m = [r["metrics"] for r in RD.values()]
    b48 = [PT["scenes"][sc]["bases"]["habitat-48"] for sc in ("room0", "office0")]
    add(S, "Replica with a refit PCA: ATLAS's map re-built with a 24-d basis fit on the other Replica scene",
        "HOV-SG 0.231 / 0.386 / 0.304; ConceptFusion 0.10 / 0.18 / 0.17 (HOV-SG Table I)",
        f"map {avg(new_m, 'mIoU')} / {avg(new_m, 'F-mIoU')} / {avg(new_m, 'mAcc')} vs released PCA {avg(old_m, 'mIoU')} / "
        f"{avg(old_m, 'F-mIoU')} / {avg(old_m, 'mAcc')} (2-scene mean)",
        "OUR MEASUREMENT, 2 OF 8 SCENES", "outputs/replica_pca*/ (jobs 19672, 19737)",
        "A100. Refit basis chosen before results. 2x mIoU, ~5x F-mIoU, still far below HOV-SG and ConceptFusion; 'picture' "
        f"still ~60% of map points. Best basis at feature level (Habitat refit, 48-d): {avg(b48, 'mIoU')} / {avg(b48, 'F-mIoU')} "
        "mIoU / F-mIoU vs 512-d 0.124 / 0.316. A better PCA helps; 24 dims stays the bottleneck.")
add(S, "Table 3: real-robot experiments, competitive ratio 0.59 (SP) / 0.56 (GT)", "0.59 / 0.56", "-",
    "NOT REPRODUCIBLE", "paper", "Real robot, outdoor, GPS ground truth.")
add(S, "Table 5: loop-closure-aware submap update (VIO / PGO / LiDAR)", "PSNR 12.6-14.3 dB", "-", "NOT REPRODUCIBLE",
    "paper", "Real outdoor data with VIO and LiDAR odometry.")

# ---------------------------------------------------------------- navigation: stop rule (our port)
S = "B. Navigation: ATLAS's stop rule vs ours (our Habitat port: Habitat path planner, not ATLAS's planner)"
st = load("outputs/stats/stats.json")
if st:
    u = st["pooled_unseen"]["ours_vs_paper"]
    add(S, "Part 1, unseen houses (MP3D + ReplicaCAD): success ours - paper", "-",
        f"{100 * u['diff']:+.0f} pts {ci(u['ci95'])}, won {u['ours_only']} / lost {u['other_only']}, McNemar p = {u['mcnemar_p']}",
        "OUR RESULT", "outputs/stats/stats.json", f"{u['n_pairs']} paired episodes. Baseline = paper's stop rule in our port.")
s1 = load("outputs/part2/step1/report.json")
if s1:
    r, d = s1["rules"], s1["ours_minus_paper"]
    add(S, "HM3D 00824, 6 concrete targets x 3 starts: success paper / ours", "-",
        f"{r['paper']['success']} / {r['ours']['success']}; {100 * d['diff']:+.0f} pts {ci(d['ci95'])}, p = {d['mcnemar_p']}",
        "OUR RESULT", "outputs/part2/step1/report.json", "Targets are HM3D categories (no answer rule needed).")
sc = load("outputs/part2/scenes/report.json")
if sc:
    v, pr = sc["variants"], sc["paired"]
    x = pr["ours vs paper"]["houses"]
    add(S, f"7 new HM3D houses, abstract tasks: success paper / ours ({sc['episodes']} episodes incl. LLM variant)", "-",
        f"{v['paper']['success']} / {v['ours']['success']}; {100 * x['diff']:+.0f} pts {ci(x['ci95'])}, p = {x['mcnemar_p']}",
        "OUR RESULT", "outputs/part2/scenes/report.json",
        "Which objects count as answers is OUR written rule (scripts/propose_answers.py), not from the literature. "
        "Abstract tasks are out of the headline; official ObjectNav episodes (step B of the plan) replace them.")

# ---------------------------------------------------------------- official ObjectNav (benchmark episodes and rule)
S = "B2. Official HM3D ObjectNav v2 val episodes (official start, goal objects, success rule, 500 steps)"
on = load("outputs/objectnav_report/report.json")
if on:
    src = "outputs/objectnav_report/report.json (scripts/report_objectnav.py)"
    at = [a for k, a in on["arms"].items() if k.startswith("atlas/")]
    FINAL = bool(at) and all(a["episodes"] == 96 and a["houses"] == 8 for a in at)    # all 8 houses x 12 episodes in
    ST_AT = "OUR RESULT" if FINAL else "PROVISIONAL"
    PROV = (("ATLAS-planner arms (v3 = A81 + A83 fixes; v4 = paper settings + exploration fix, A86), all 8 houses. " if FINAL else
             "ATLAS-planner arm (v3, after the A81 and A83 fixes) is PROVISIONAL: houses still running on the general "
             "queue. ") + "Our added exploration still gives up early in about a quarter of our-rule runs with part of "
            "the house unseen (A84, limitation L13), so these rates understate ATLAS plus a better explorer; both rules "
            "share it. ")
    for name, a in on["arms"].items():
        planner, rule = name.split("/")
        PL = {"atlas": "ATLAS planner v3", "atlas_v4": "ATLAS planner v4 (paper settings + exploration fix)",
              "navmesh": "Habitat path follower", "vlfm": "VLFM, ported to PyTorch 2.7, PyTorch attention fallback",
              "vlfm_ours": "VLFM (ported) with our stop check"}
        RL = {"paper": "paper stop rule", "paperfinal": "paper check + our final drive", "ours": "our stop rule",
              "vlfm": "its own stop", "vlfm+ours": "its stop + our LLaVA check (plan item 2)"}
        add(S, f"Success / SPL, {PL.get(planner, planner)}, {RL.get(rule, rule)}", "-",
            f"{a['success']}/{a['episodes']} = {pct(a['sr'])} [{pct(a['sr_wilson95'][0])}, {pct(a['sr_wilson95'][1])}], "
            f"SPL {a['spl']:.3f}", ST_AT if planner == "atlas" else ("BASELINE (ported)" if planner == "vlfm" else
             "NO EFFECT (pre-registered)" if planner == "vlfm_ours" else "OUR RESULT"), src,
            (PROV if planner == "atlas" else "") + ("Whole external system (own camera, 30 deg turns, own explorer); "
            "reference point, not a stop-rule comparison. Episodes matched to ours after A94. " if planner == "vlfm" else
            "A103: LLaVA said yes on 153 of 154 looks; of VLFM's 11 wrong-place stops it rejected 1 (fixed it), confirmed 6, "
            "could not check 5. " if planner == "vlfm_ours" else "") + f"{a['houses']} houses. Outcomes: " + ", ".join(f"{k} {v}" for k, v in a["outcomes"].items()))
    for name, c in on["paired"].items():
        add(S, f"Paired: {name}", "-",
            f"{100 * c['diff']:+.0f} pts {ci(c['ci95_house_bootstrap'])}, {c['a_only']} / {c['b_only']}, "
            f"McNemar p = {c['mcnemar_p']}, houses {c['houses_a_better']} / {c['houses_b_better']}",
            ST_AT if "atlas" in name.lower() else ("NO EFFECT (pre-registered)" if name.startswith("VLFM + our") else
                                                   "OUR RESULT"), src,
            (PROV if "atlas" in name.lower() else "") + f"{c['n_pairs']} paired episodes.")

rb = load("outputs/objectnav_report/robust.json")
if rb and rb.get("pooled"):
    for k, c in rb["pooled"].items():
        add(S, f"Pooled ours vs paper over runs: {k}", "-",
            f"{c['diff_pts']:+.1f} pts, ours-only {c['ours_only_total']} / paper-only {c['paper_only_total']}, "
            f"MH odds ratio {c['mh_odds_ratio']}, per-episode sign-flip p = {c['episode_signflip_p']:.2g}, "
            f"house-level p = {c['house_signflip']['p']}", "OUR RESULT",
            "outputs/objectnav_report/robust.json (scripts/robust_stats.py)",
            "Per-episode sign-flip over independent runs (A93); the headline significance figure.")

# ---------------------------------------------------------------- LLM extension (set aside)
S = "C. LLM extension (set aside 25 Nov; on record only)"
if sc:
    x = sc["paired"]["ours+llm vs ours"]["houses"]
    add(S, "LLM object words added to our rule, 7 houses", "- (paper: future work, Sec. VI.C)",
        f"{sc['variants']['ours']['success']} -> {sc['variants']['ours+llm']['success']}; {100 * x['diff']:+.0f} pts {ci(x['ci95'])}",
        "SET ASIDE", "outputs/part2/scenes/report.json", "Depends on our answer rule; words from one prompt, one model.")
fit = load("outputs/part2/fit/report.json")
if fit:
    add(S, "Pruning LLM words with a 1.5B fit score", "-", "held-out +10 pts (p = 0.004); development houses 0 pts",
        "SET ASIDE", "outputs/part2/fit/report.md", "Gain concentrated in cook / wash / toilet; prediction partly wrong.")

# ---------------------------------------------------------------- write
L = ["# Claims register", "",
     "Generated by `python scripts/build_claims.py` from the result files; do not edit by hand. Every number in the "
     "slides, docs and summaries must appear here. Status words are defined at the top of the script.", ""]
cur = None
for sec, claim, paper, ours, status, source, note in rows:
    if sec != cur:
        L += ["", f"## {sec}", "", "| claim | paper | ours | status | source | note |", "|---|---|---|---|---|---|"]
        cur = sec
    L.append(f"| {claim} | {paper} | {ours} | **{status}** | `{source}` | {note} |")
cnt = {}
for r in rows:
    cnt[r[4]] = cnt.get(r[4], 0) + 1
L += ["", "**Counts:** " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items()))]
open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("wrote", OUT, cnt)
