# Resume here (updated 3 Dec 2026, late)

## Plan after Replica (proposed 3 Dec, not approved yet): every claim on a solid base

Rule for every claim: protocol + predictions frozen in docs/rounds.md BEFORE the run; same episodes for all arms
(paired test); >= 2 independent runs or held-out data; numbers only from JSON via scripts/build_claims.py.

| # | Claim | Now | Missing | Action | GPU |
|---|---|---|---|---|---|
| 0 | A101: set_task does not damage navigation maps | open | which call matters | job 19930 (running) | 0.3 h |
| 1 | Replica: ATLAS's released 24-d PCA collapses 3D labels | 2 of 8 scenes | the other 6 (HOV-SG averages 8) | 6 scenes, released + leave-one-out 24-d refit | ~4 h |
| 2 | Our stop check beats ATLAS's (ObjectNav, 96 eps) | pooled 3 runs, p = 1e-5 | only inside weak explorers (VLFM 47% vs ours 22%) | our check inside VLFM, same 96 eps, VLFM-own-stop vs ours | ~8 h |
| 3 | LLM object words help abstract tasks | SET ASIDE (+19 pts) | answers judged by our own rule; one prompt; one run | answers labelled blind by 2 people (kappa); 3 prompts; repeat run; 7 held-out houses | ~9 h |

## 3 Dec (late): A101, set_task changes ATLAS's map (cause open)

- Video run 19510 mapped worse because of set_task, not rendering (job 19886): 5 cm coverage 35.8% -> 21.2% (room0, 300 frames).
- Not features (CPU probe 19897: bit-identical), not relevancy, not RNG (job 19911: seeds 1-3 all 35.8%; RNG-protected switch 20.9%).
- A101c (job 19930): the single set_task BEFORE the first map step causes it (21.2% vs 35.7% from frame 60 on); GPU
  features bit-identical; each rebuild leaks ~1 GB. Navigation maps are built in this state (stop-rule comparisons
  unaffected; reproduction numbers unaffected). Mechanism open.
- Plan item 2: `run_vlfm.py --check ours` (LLaVA via `scripts/llava_worker.py`, atlas env); smokes 19932/19940/19944
  failed (old transformers; venv interpreter path; VLFM clears robot_xy each step), all fixed; 20021 runs
  (same outcomes as VLFM on 2 eps); out-of-view-stop amendment added. FULL RUN DONE (20091-92, A103): 46/96 vs
  45/96, +1 pt, p = 1.0: no effect (LLaVA says yes to VLFM's wrong stops: real objects, wrong instance). Deck/Q&A/guide updated. Full run (96 eps, ~6-8 GPU-h) needs the user's OK.
- Plan item 3: blank sheets `labelling/labeller_{A,B}.csv` + README; `scripts/rescore_abstract.py` (reproduces 528/528
  with the old key). Waiting for two blind labellers.

## 3 Dec (morning): Replica benchmark DONE, 2 scenes (A98, job 19510)

- ATLAS port on Replica room0 / office0, HOV-SG's Table I protocol: mIoU 0.015 / 0.013 (HOV-SG 0.231, ConceptFusion 0.10).
  Geometry aligned (6 mm; ~90% of GT within 20 cm); one predicted class dominates the map; only 'table' scores.
- JSON + label images in `outputs/replica/`; videos on `D:\ProjectAtlas_data
eplica\{room0,office0}ideo.mp4`.
- Jobs 19506 (cv2 non-contiguous array) and 19509 (background not first) failed and were fixed (A98 failures 6, 7).
- Diagnostic DONE (A99, job 19534, 51 min): the paper's 24-d PCA is the cause. Same points: 512-d mIoU 0.157 / 0.091,
  24-d 0.020 / 0.011 (~8x); 24-d calls 75% of points 'picture'. Map = raw 24-d frames (mapping adds no loss); vocabulary
  and background prompt minor. JSON in `outputs/replica_diag/`. Updated: log A98/A99, claims, deck slide 12,
  Q&A, complete study guide (local + live).
- PCA refit DONE (A100, jobs 19672 preempted + 19737): map with a 24-d basis fit on the other Replica scene: mIoU / F-mIoU
  0.032 / 0.111 vs released 0.016 / 0.023 (2x / ~5x), still below ConceptFusion (0.10 / 0.18). Best at feature level:
  Habitat refit 48-d (0.067 / 0.213 mean) vs 512-d 0.124 / 0.316. Files `outputs/replica_pca*`, `models/pca_replica_from_*`
  (cluster). Possible next: our Habitat/Replica PCA refit or 48-d
  on Replica (ask first); other 6 scenes not run.

## 3 Dec (early): job 19440 DONE (A95, A96); docs updated + republished

- A96, paper's scoring on HM3D: mIoU / mAcc / F-mIoU 0.075 / 0.151 / 0.085 vs paper 0.15 / 0.27 / 0.16 (ScanNet): about half.
  68-class score repeats (0.022). Bed 0.70; chair, sofa 0.
- A95, re-map test: 5 m 3.46 M Gaussians, 19.65 GB; 2 m out of memory at frame 1,055. Paper's 16.32 GB lies between
  our two readings: Table 6 stays NOT REPRODUCED (bracketed). Claims rebuilt; deck slide 12, Q&A, study guide republished.
- Next proposed: the same benchmark on Replica (HOV-SG's other dataset, published baseline numbers there).

## 2 Dec (night): noise repeat DONE; A95/A96 job 19440 queued (Jatin)

- Noise repeat (19333/34, Prasham): 11 of 48 outcomes flipped (23%), both ways; paired 8 / 0 -> 8 / 1 (p 0.039).
  Written into A90, slide 17, journey, study guide, published_baselines. JSON in `outputs/objectnav_atlaslp_v3_repeat/`.
- Job 19440 (`hpc/repro_a95_a96.sbatch`, Jatin's account, user-approved): A96 seg3d with HOV-SG's ScanNet-20 protocol
  on HM3D -> `outputs/repro_seg20/repro.json` (`seg3d.hovsg_scannet20`); A95 Table 6 'none_remap' (2 m / 5 m submaps,
  never offloaded, densify vs current submap) -> `outputs/repro_hovsg_remap/repro.json`. Paper target: 16.32 GB, ~2.6 M.
  Then update A95/A96, claims (`scripts/build_claims.py`), Q&A Table 4 answer, study guide, deck if the story changes.

## 2 Dec (evening): VLFM DONE on matched episodes (A94); everything updated

- VLFM, ported: **45/96 = 47% [37, 57], SPL 0.193** on exactly ATLAS's 96 episodes (18736-39 + rerun 19345 after the
  first-N selection bug). 18 pts above our best arm (follower + ours, p = 0.005). 35 of its 51 failures are stops.
  Extra first-N episodes in `outputs/vlfm_firstN/` (unused).
- Updated + republished: published_baselines, claims, deck v2 slides 16-17, Q&A Q7, study guide s.17, journey st. 10.
- Running: noise repeat on Prasham (19333 running since 17:39, 19334 queued) -> `outputs/objectnav_atlaslp_v3_repeat`;
  then `python scripts/robust_stats.py` ("Noise repeat" section) and update A90/A93, slide 17 row, study guide.
- Proposed next (user said the reproduction is weak): Table 4 on the paper's 5 ScanNet scenes (needs user to sign
  the ScanNet terms), Table 6 no-submaps diagnosis (no GPU first), Fig. 12 retrieval on ScanNet.

## 2 Dec: A86 v4 runs DONE and reported (A92); VLFM fixed and re-testing (A91)

- All v4 jobs completed (Prasham 18724-31, Jatin 18732-35); 288 episode JSON copied to `outputs/objectnav_atlaslp_v4/`;
  `python scripts/report_objectnav.py` has the new rows. Headline: final drive alone +0 pts (p = 1.0); **our check
  alone +10 pts [+6, +16], 15 / 5, p = 0.041, houses 7 / 0** (fragile: one flipped win loses p < 0.05).
- VLFM: 3 bugs fixed (A91: GroundingDINO `_C` -> `hpc/vlfm_patch_gdino.sh`; observations on GPU; no manual
  `policy._reset()`, which had left the target name empty). Smoke 19330 works (1 of 2 success). Full jobs 18736-39
  RELEASED 2 Dec, run one at a time -> `outputs/vlfm`; then copy JSON back and `python scripts/report_objectnav.py`
  (VLFM arm + VLFM-vs-ours rows added).
- Robustness stats (A93): `python scripts/robust_stats.py` -> pooled over 3 runs +14.2 pts, p = 1.1e-5.
- Waiting on the user: noise repeat on Prasham's account (~5 GPU-h; blocked without explicit OK); Vaibhav's
  follower-ablation results (18740-42) need access approval.
- Still to update with A92: claims (`scripts/build_claims.py`), deck v2 slides 16-17, Q&A, study guides, journey
  station 10, `docs/published_baselines.md`. Noise repeat (Mohil, 18749/50) still crashed, resubmit only on ask.


## 1 Dec: tests read, full runs submitted (engineering log A87-A89)

- Tests 18475 + 18471 both ran (same config) and DISAGREED (A87): runs are not deterministic across nodes.
  JSON in `outputs/objectnav_v4_test/` and `outputs/objectnav_v4_test_copy18471/`.
- VLFM test 18476 crashed on `action_space` (A88); fixed in `scripts/run_vlfm.py`; second bug (PointNav config) fixed in `atlas_sim/vlfm_compat.py`; smoke test **18747** (jatin).

| jobs | account | what | output |
|---|---|---|---|
| 18747 | jatin (`plaksha`) | VLFM smoke test (2nd; 18723 found a 2nd bug), 00824, 2 episodes | `outputs/vlfm_test` |
| 18736-18739 | jatin | VLFM full, 2 houses per job, **HELD**: `scontrol release 18736 18737 18738 18739` once 18747 runs episodes; else `scancel` | `outputs/vlfm` |
| 18732-18735 | jatin | v4 ATLAS planner, rule `paperfinal`, 2 houses per job | `outputs/objectnav_atlaslp_v4` |
| 18724-18731 | prasham (`plaksha2`) | v4 ATLAS planner, rules `paper ours`, one house per job | `outputs/objectnav_atlaslp_v4` |
| 18749, 18750 | mohil (`plaksha4`, general) | **noise repeat (A90)**: v3 config, rules paper + ours, houses 00813 / 00853, ~5 GPU-h | `outputs/objectnav_atlaslp_v3_repeat` |
| 18740-18742 | vaibhav (`plaksha3`, general) | follower ablation, rule `paperfinal` | `outputs/objectnav` |

Check: `ssh plaksha 'squeue -u $USER'` (same for plaksha2, plaksha3); logs in `~/project-atlas/logs/objnav-<job>-*.log`,
`logs/vlfm-<job>.out`, `logs/vlfm-servers-<job>/`. A job that hits 4 h: resubmit the same command (episodes resume).
Noise repeat submitted (A90): compare with `outputs/objectnav_atlaslp_v3/` per episode.


**Status check 1 Dec (later):** 18732-34 (jatin) and 18724-27 (prasham) COMPLETED; 18735 and 18728 running; 18729-31,
18747, 18740-42 queued; VLFM 18736-39 still held. **Noise repeat 18749/18750 FAILED in seconds** (no GPU hours used):
`run_objectnav.py:92 glob(*.basis.glb)[0] IndexError` + `gpus=0`. Likely cause, not yet checked: ATLAS_SHARED_USER not
exported and GPU request missing on general QOS. Fix + resubmit only after asking the user.

## Earlier save (30 Nov), kept for reference

## Next steps

1. Read the two tests. ObjectNav: no crash/OOM; `paperfinal` ends with "VLM yes (paper rule) + final approach" and drives up;
   v4 looks at frontiers (fewer 'explored everything' than A83's 2/8 diag). VLFM: all 4 servers up (GroundingDINO saw no
   GPU in job 17042; servers now start staggered), episodes finish.
2. Full runs (Vaibhav agreed; user approved):
   - ATLAS planner v4, 8 houses, `RULES="paper paperfinal ours"`, `LP=atlas QUANT=4bit SEQ=1 LIMIT=12`,
     `EXTRA="--local-map-radius 10 --region-rel 0 --object-rel 0 --replan-every 5 --explore-v4"`,
     `OUTROOT=outputs/objectnav_atlaslp_v4`, 48 GB slice, one house per job (~3-4 h). ~26 GPU-h.
   - Follower ablation: `RULES=paperfinal`, `LP=navmesh`, `OUTROOT=outputs/objectnav`, `QUANT=4bit`, `LIMIT=12`. ~6 GPU-h.
   - VLFM: `hpc/vlfm_eval.sbatch`, 8 houses, `LIMIT=12`, `OUTROOT=outputs/vlfm`. ~6-8 GPU-h.
   - General accounts (`--account=general --qos=general`, `ATLAS_SHARED_USER=jatin.sharma.ug23`): vaibhav, mohil
     (`plaksha4`) at most 10-12 GPU-h each (Kunal removed 30 Nov: job cancelled, files, key and access removed) (unknown whether general use is free; ask admins).
     Jatin (`plaksha`) and Prasham (`plaksha2`) reset 1 Dec: course QOS, up to ~25 h each. **Never use H200.**
3. Copy back JSON only, then `python scripts/report_objectnav.py` (new rows: paperfinal, 'final drive alone',
   'our check alone', v4 vs v3). Check the A86 predictions; update A86, L13, A85 status, slides (new slide for the
   ablation + v4), claims (`scripts/build_claims.py`), Q&A sheet, study guide, journey page station 10,
   `docs/published_baselines.md` VLFM row.

## Companion pages (in `docs/artifact_sources/`)

- Journey (stations 0-10): `docs/artifact_sources/journey.html`
- Q&A sheet: `docs/artifact_sources/qa_sheet.html`
- Study guide (older, 29 Nov): `docs/artifact_sources/study_guide.html`
- Complete study guide (current): `docs/artifact_sources/study_guide_complete.html`
- Talk deck: `docs/presentation/deck_v2/index.html`

## Code state

All committed on `main` (last commits: CLOSER citation + ablation/A85/v4 code 818e989, A86 f86dc4a, VLFM b09aa19).
New code is off by default, so earlier results reproduce. Latest code copied to all five accounts' `~/project-atlas`.

Live pages after A103 (4 Dec): deck 1796385880-2641, Q&A 1796385873-e535, complete study guide 1796385874-0610.
A104 (4 Dec, offline): the ~1 GB per set_task rebuild does NOT pile up across ObjectNav episodes (peak memory flat with run order, 672 episodes).
Report (8 Dec): docs/report/atlas_report.tex -> .pdf, 7 pages (problem box p.1, results, feedback section 6). Authors from account names: confirm with the team.
