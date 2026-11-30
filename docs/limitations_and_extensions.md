# ATLAS's limitations, seen in simulation, and what we build on them

Each limitation below is either stated by the paper or found by us in Habitat. For each: the evidence, why it matters,
the robot's hardware budget it must respect, and what we did. The hardware is a hard constraint throughout.

**The robot (paper Sec. IV.C, Table 2):** Clearpath Jackal; **RTX 4000 Ada SFF, 20 GB** GPU; Ryzen 5 3600 CPU; **32 GB
RAM**; ZED 2i stereo camera (RGB, depth, visual-inertial odometry); mapping at **320×240, 1 Hz**; continuous planner
1 Hz, discrete planner 0.2 Hz. Measured budget of our full stack on HM3D (mapping + CLIP-DINOiser + LLaVA-OV 0.5B +
display heatmaps): **14–17 GB peak** (17.0 GB with words, 7 new houses), so roughly **3–4 GB of GPU headroom** and ~0.4 s per agent step (the robot maps at
1 Hz, so a step budget of ~1 s).

| # | limitation | stated by | evidence in simulation | status / what we did |
|---|---|---|---|---|
| L1 | **One LLaVA "yes" ends the task, never checked** | ours (paper: one run per task, p. 14) | paper's rule 11–50% success, 50–89% false stops in unseen houses | **Fixed**: check before stopping (`docs/stop_rule_design.md`); +35 pts unseen houses, +44 pts HM3D |
| L2 | **No success rate, no repeats** | paper p. 14 ("inadequate to evaluate statistical repeatability") | – | Every result here: success vs ground truth, 3 starts, paired tests, intervals |
| L3 | **Abstract tasks** ("place to rest") | paper Sec. VI.C | paper's rule 0 of 19 starts not beside an answer; ours 61% → 11% concrete → abstract (p = 0.004) | **Measured** (Step 3); LLM words recover 89% of the gap (Step 4); 7 new HM3D houses done: paper's rule 27/132 vs ours 36/132, +7 pts [-2, +16], p = 0.15 (n.s.; answers judged by our written rule) |
| L4 | **Fixed look-alike list breaks abstract tasks** | ours (A63) | CLIP on "rest" answers 0.013 under ours | **Fixed**: task-aware look-alikes (CLIP-similarity rule); next: per-task generated look-alikes |
| L5 | **24-number PCA loses semantics** | paper Sec. VI.C (claims "sufficient") | 2D segmentation mIoU 0.16 full vs 0.05 paper's PCA (Round 5); 3D map mIoU 0.021 over 68 HM3D classes (reproduction); "sofa", "bed" and "dining table" retrieve the same region (A67) | Measured; reproduction below |
| L6 | **The decomposer must fit the robot** | ours | the paper uses no LLM for planning (only CLIP + LLaVA-OV as the stop check; an LLM decomposer is its Sec. VI.C future work). A 7B (≈14 GB bf16) cannot sit next to the 14–16 GB stack on the 20 GB card; the 0.5B cannot decompose (answers "sure, ..."). Our runs' words were made **once, offline, on a cluster GPU**, not on robot hardware. Measured on CPU, 12 threads, no GPU (job 16953, `outputs/part2/taskfit/robot_budget.md`): 7B 2.8 s per task, **19.5 GB peak RAM**, 155 s to load; 1.5B fit scoring 5.7 s per task, ~3 GB | **Fits only one step at a time**: run before driving, then free the RAM (19.5 of 32 GB). Times are a lower bound: the cluster CPU (EPYC 9335) is faster per core than a Ryzen 5 3600 and has native bf16, which the Ryzen lacks. A robot-only variant (1.5B lists *and* scores the words) is the clean fix |
| L7 | **Right check, wrong word** | ours (A64) | 6 of 13 wrong stops beside an LLM word that is not an answer | **Tested, set aside (25 Nov)**: a 1.5B model drops low-fit words before the run (offline: 6 of 18 wrong stops removed, 0 successes lost); held-out houses +10 pts (p = 0.004) but development houses 0 pts, gain concentrated in cook / wash / toilet (`outputs/part2/fit/report.md`) |
| L8 | **Render-before-drive "not investigated"** | paper p. 13 | 0 of 2,638 steps went to drives later rejected | Built, measured, **not useful here** (A65) |
| L9 | **Single floor** (2D distances, 2D planning) | ours (A66) | all 6 HM3D scenes covering every task are multi-floor | Restricted to single-floor houses now; multi-floor deferred |
| L10 | **Odometry dependence** | paper Sec. VI.B | depth noise + pose drift sweep (Round 5) | Measured in Part 1 |
| L11 | **Free floor plan in our port** (Habitat navmesh instead of ATLAS's chance-constrained planner) | ours (A31) | both rules get it equally | Known limit; the planner's collision check (Eq. 2–4) is reproduced as a timing test (Fig. 15) |
| L12 | **Memory claims on one trajectory, one GPU** | paper Table 6 | reproduction below | On our path: ordering holds, GB ~30% lower (partial). On HOV-SG's poses: not reproduced (9.2 / 8.5 / 9.8 GB at 5 m radius; 12.0 / 15.0 / 13.0 GB whole-GPU at the paper's 10 m radius: 2 m < 5 m now holds, no-submaps still lowest-but-one) |
| L13 | **Our exploration with ATLAS's planner gives up early** (ATLAS has no exploration; we added nearest-frontier exploration on the robot's own map, A76) | ours (A81-A84) | final v3: 40 of 96 our-rule runs end 'explored everything'; 14 had seen the whole house, 26 had not (18 under 40% seen) | Two fixes made (A81 frontiers over all submaps; A83 depth-based unknown cells, reached goals excluded at 0.5 m). Remaining cause: frontiers at reached goals never resolve. Untested fixes: 360-degree look at each frontier, clearable obstacle cells. ATLAS-planner success rates are therefore a lower bound for 'ATLAS + good exploration' |
| L14 | **Part 1 scored at 2 m** (the ObjectNav challenge uses 1 m; Batra et al. 2020) | ours | `outputs/stats/radius.md` | **Measured (no new runs):** at 1 m over the 3 unseen houses, paper's rule 11% vs ours 39%, p = 0.0007 (2 m: 35% vs 70%). Holds in both ReplicaCAD layouts; not in MP3D (22% vs 11%, n.s.); apartment 0 vs 0, because Part 1's rule confirmed from 1.5-2.5 m without driving up. The official ObjectNav runs (0.1 m rule) are the strict test |

## The LLM: what the paper uses vs what we added

| | paper (ATLAS) | our reproduction | our extension (Part 2) |
|---|---|---|---|
| CLIP ViT-B/16 (map features, where to go) | yes | yes | yes |
| LLaVA-OneVision as the stop check (image + task -> yes/no) | yes (size not stated; we use 0.5B) | not needed (mapping, render, segmentation, collision timing) | yes, plus our check before stopping |
| LLM that turns an abstract task into object words | **no**; Sec. VI.C names it as future work ("may be necessary to decompose the tasks ... but potentially adding another layer of complexity") | no | yes: LLaVA-OV 7B text-only, once per task, before driving |
| small LLM that scores word fit | no | no | yes: Qwen2.5-1.5B (ours+llm+fit) |

So every "+llm" number is our addition, reported apart from the paper's rule and from our stop rule without words.
The paper never says in one sentence "no LLM because of the hardware", but it builds every design choice around the
robot's limited compute: "deployment on resource-constrained robots" (Sec. I), "a SWaP-constrained platform" (Sec. I,
III), PCA instead of a learned decoder because decoding "is difficult to implement on the limited computational budget
available on a robot" (Sec. III.A), "mapping and planning online despite compute constraints" (Sec. VI.A), and it
calls the LLM decomposer "another layer of complexity" (Sec. VI.C). Reading that as a hardware reason is consistent
with the text. The budget above shows why: on the robot the 7B could only run on the CPU, before the robot moves,
using 19.5 of the 32 GB RAM.

**No model is trained.** The 7B and the 1.5B are used as downloaded (inference only). The only fitted value is the
1.5B's yes/no threshold τ = 0.439, one number picked on 00824's labels. In the simulation runs no LLM is loaded at
all: the words and their fit scores were computed once beforehand and are read from frozen JSON files
(`data/tasks/*_decomposed*.json`), so the runs' GPU memory is the same as without words. On a robot this step would
run on the CPU when the task arrives, before driving.

**Planning is 2D, the map is 3D.** The map stores 3D Gaussians, so a bed upstairs would be in the map once seen, but
the robot's state is SE(2) with "height above the ground plane set to zero" (Sec. III.B.2): a wheeled Jackal cannot
plan up stairs, and the paper tests no multi-floor building. Our success measure is 2D too, hence single-floor houses
(L9).

## How correct are the LLM's words? (checked against the written answer rule)

**What "correct" means.** One written rule decides which object categories answer each task:
`ACCEPT` / `NOT` in `scripts/propose_answers.py` (for example: "rest" = bed, couch, sofa, armchair, ...; a plain chair,
a stool or a desk chair are NOT answers). It was written and approved before the runs, and it is applied the same
way to every house. It is a judgement: someone else could accept "chair" for "rest". Every number below is
relative to this rule.

| task | 7B words (prompt sees only the task phrase) | correct | after 1.5B fit (tau 0.439) | correct |
|---|---|---|---|---|
| rest | bed, couch, chair, ottoman | 2/4 | unchanged | 2/4 |
| wash | sink, soap / paper towel / hand sanitizer dispenser | 1/4 | sink | 1/1 |
| cold | refrigerator, freezer, icebox, cooler | 2/4 | unchanged | 2/4 |
| meal | dining table, kitchen counter, refrigerator, microwave | 1/4 | dining table, kitchen counter | 1/2 |
| toilet | toilet, bathroom vanity, toilet paper, bidet | 1/4 | toilet | 1/1 |
| cook | oven, stove, microwave, refrigerator | 3/4 | oven, stove | 2/2 (lost microwave, a correct word) |
| work | desk, chair, table, computer tower | 1/4 | desk, table | 1/2 |
| warm | couch, radiator, blanket, fireplace | 1/4 | unchanged | 1/4 |
| **all** | | **12/32 = 38%** | | **11/20 = 55%** |

- The **first** word is correct for 7 of 8 tasks (not "warm": couch first, fireplace last).
- The wrong words are not nonsense: they are things found *near* the answer (dispensers by a sink, a chair at a
  desk). That is exactly what produced the "right check, wrong word" stops (L7).
- The fit step removed 11 wrong words and 1 correct one (microwave for "cook").

**The cut-off tau.** The 1.5B's fit score is P(yes) to "Would a {word} be a good answer?". tau is the value that
maximises Youden's J (true-positive rate minus false-positive rate; Youden 1950) on house 00824's labels only, then
applied unchanged everywhere. Ranking quality (ROC AUC over 704 task-object pairs, 55 answers): 1.5B 0.93 overall
but **0.70 on the hard cases** (the 7B's own wrong words); 7B 0.98 / 0.76; 0.5B 0.70 / 0.46. The 3B's scores
collapse (its tau came out 0.0002), which shows the threshold is model-specific and fragile.

**Robustness, honestly.** Not established. Each word list comes from one prompt, one model, greedy decoding, one
run: no paraphrases, no sampling, no second model agreeing. The fit model is weakest on exactly the cases that
matter (AUC 0.70). What *is* robust so far is the downstream effect: with these words, success rose in all 5 new
houses (28% -> 48%, p = 0.0001), because the stop check still verifies each candidate with the camera. The held-out
fit run (job 16762) tests whether the pruning helps beyond that.

## Port fidelity: ATLAS component by component (25 Nov)

Compared line by line with the released code (`reference/atlasnav-main`) and the paper's Table 2. "Same" = the
upstream code or value is used unchanged; anything else says what differs and why.

| component | ATLAS (paper / released code) | our Habitat port | status |
|---|---|---|---|
| Language features | CLIP-DINOiser, ViT-B/16, 512-d, PCA to 24-d (`ipca_coco_indoor_24.pt`) | same model; released PCA in the reproduction and the official ObjectNav runs (A77); our Habitat refit in rounds 1-7 (A6) | same from A77 |
| Mapping | SplaTAM-style 3DGS, 320x240, depth <= 5 m, 10 iterations, keyframe every 5, window 5, pruning as `active_gs_robot.py` | same values (`atlas_sim/mapper.py` SLAM dict) | same |
| Map update rate | Table 2: 1 Hz; code `map_every=1` (on a 1 Hz stream) | reproduction: every frame (the code; HOV-SG frames have no timestamps); navigation: every 4 actions (4 x 0.25 m at the paper's v_max 0.9 m/s = 1.1 s, about 1 Hz) | decided, A78 |
| Submaps | 2 m indoor; local map radius R_map 10 m (Table 2); code default 5 m | ported `submap.py`, 2 m. R_map: 10 m in the Table 6 rerun (job 17086, A75); **6 m (our `AtlasMapper` default) in every navigation run, including all official ObjectNav runs**, because `run_objectnav.py` never passed the radius (found in the 29 Nov audit, A85). Shared by both stop rules | deviation, stated (A85) |
| Region / object relevance thresholds (which map regions become planner nodes) | code defaults 0.5 / 0.7 (`active_gs.py`); the released launch file loads `local_planner.yaml`, which sets both to 0 | 0.3 / 0.5, our choice in the first port (commit bf5126e), not documented until A85. Shared by both stop rules | deviation, stated (A85) |
| Discrete planner rate | 0.2 Hz, every 5 mapping iterations (Sec. III.C) | every 2nd map update (every 8 moves, about 0.5 Hz) | deviation, stated (A85) |
| Hierarchy / regions | agglomerative tree, depth 3, <= 100 leaves | ported `clustering.py` | same |
| Discrete planner | topological graph over submap and region nodes, maximise relevancy under a travel budget | ported `topological_graph.py` (`atlas_sim/planner.py`, PORT-marked changes only); region centres transformed once, where upstream applies `first_cam2world` a second time to coordinates already in the world frame (A7) | same, one fix |
| Exploration | none (planner visits nodes already in the map; Gaussian-frontier call commented out, and the 'nearest unvisited 5 m cell' it computes is never added to the graph) | needed in Habitat or the robot stalls (A8): navmesh samples (rounds 1-7, privileged); with ATLAS's planner, nearest frontier of the robot's own map (Yamauchi 1997, as used for ObjectNav by VLFM, Yokoyama et al. 2024) (A76) | added, literature method |
| Local planner | mpl_py motion primitives, 3-sigma Gaussian collision rule, `local_planner.yaml` | vendored mpl_py unchanged + Habitat glue (A72-A73); robot_size 0.67 m (Clearpath Jackal 508 x 430 mm, circumscribed radius 0.334 m; yaml 1.2 cannot pass 1 m doors; the paper's 0.7 m radius is the r* parameter); start-collision escape | ported, stated |
| Rounds 1-7 local planner | (as above) | Habitat navmesh follower (privileged) | deviation, stated in every result |
| Collision check radius r* | Eq. 4, Table 2 | implemented from Eq. 2-4 (not in released code) | reproduced (5.1 m) |
| Stop check | LLaVA-OneVision 0.5B, 4-bit NF4; asked "Are there {task} in this image? Please answer with yes or no" when a pixel closer than 6 m has 512-d relevancy > 0.7, every 11th frame (`check_termination`) | rounds 1-7: fp16, 0.6, 2.5 m, every 2nd map, our wording (our choices, undocumented); ObjectNav: all exactly upstream (A76, A78) | same from A78 |
| Final approach (ours) | not in the paper (it stops where the check says yes) | drive to 0.7 m: official ObjectNav success needs the robot within ~1 m of the object (Batra et al. 2020) | ours, literature-based |
| GPU memory measure (Table 6) | not stated | whole-GPU use (nvidia-smi view) as the headline, PyTorch peak beside it: Table 6 compares different codebases | decided, A78 |
| Robot / sensor | Jackal, ZED camera, RTX 4000 Ada 20 GB | camera 320x240, HFOV 90, 1.25 m; MIG slice of an RTX PRO 6000 (24 GB); discrete moves 0.25 m / 10 deg | simulator, stated |

## Reproduction of the paper's numbers

**Single source of truth:** `docs/claims.md` (generated by `scripts/build_claims.py`). This section explains; the
numbers and verdicts there win if the two ever differ.

**Setup** (`scripts/reproduce_atlas.py`, job 16701, 65 min): HM3D 00824 (the paper's Table 6 scene), the paper's own
PCA (`ipca_coco_indoor_24.pt`), every frame mapped (upstream `map_every=1`), local-map radius 5 m (upstream default),
a fixed coverage trajectory (14 farthest-point waypoints on the navmesh, a 360° turn at each; 1,063 frames, 65 m,
79 m² of walkable floor). GPU: one 24 GB MIG slice of an RTX PRO 6000 (robot: RTX 4000 Ada SFF, 20 GB). Full report:
`outputs/repro/report.md`; plots `table6.png`, `fig15.png`, `fig12_render_vs_real.jpg`.

| paper result | paper | ours | reproduced? | why the numbers can differ |
|---|---|---|---|---|
| **Table 6** peak GPU memory, 2 m / 5 m / no submaps | 9.68 / 12.51 / 16.32 GB | **6.95 / 7.69 / 10.73 GB** | **Partial**: ordering holds (none ÷ 2 m = 1.54×, paper 1.69×), absolute values ~30% lower | our own camera path. The paper's data came from HOV-SG's recorded poses, which ARE published (2,253 frames): re-run on them below |
| **Table 6 on HOV-SG's poses** (the paper's stated source; criterion fixed before the run) | 9.68 / 12.51 / 16.32 GB | **9.18 / 8.50 / 9.75 GB** | **Not reproduced**: 2 m matches (−5%), but the ordering fails and no-submaps is 40% lower | 2,253 frames rendered 1080×720 → 320×240 (job 17009). Without submaps our map stays at ~1.2 M Gaussians, so memory never grows as in the paper; with submaps revisited areas are mapped again (2.5 M / 2.9 M Gaussians in total). The paper's mapping settings beyond Table 2 (densification, input resolution) are not stated, so the cause is open |
| **Table 6 on HOV-SG's poses, R_map 10 m** (paper Table 2; whole-GPU memory, criterion and measure fixed before the run, A78) | 9.68 / 12.51 / 16.32 GB | **12.03 / 14.97 / 12.97 GB** (PyTorch peak 9.26 / 11.82 / 10.17) | **Not reproduced**: 2 m < 5 m now holds and 5 m is +20%, but no-submaps (−21%) is below 5 m, and 2 m is +24% | job 17086 (A79). The radius explains the 2 m vs 5 m order, not the no-submaps row: without submaps the map stays at ~1.2 M Gaussians, while 5 m submaps reach 1.95 M (revisited areas mapped again). `outputs/repro_hovsg_r10/table6.png` |
| Table 4 time per frame | 0.21 s (ScanNet, their GPU) | 0.56 s median | **not comparable** | different GPU (a MIG slice) and dataset |
| Render quality, training views | no indoor value (20.69 / 0.80 / 0.33 m is OUTDOOR, Table 4) | PSNR 22.8, SSIM 0.79, RMSE 0.12 m | **our measurement only** (earlier "yes" withdrawn: wrong table) | – |
| Render quality, next (unseen) views | – | PSNR 20.2, SSIM 0.73, RMSE 0.15 m | new measurement | – |
| 2D semantic mIoU from map renders | 0.30 (5 outdoor classes) | 0.03 (64–66 HM3D classes) | not comparable | open vocabulary over 66 fine classes is much harder than over 5 |
| **Table 4 3D segmentation** mIoU / mAcc / F-mIoU | 0.15 / 0.27 / 0.16 (ScanNet, 20 classes) | 0.021 / 0.061 / 0.057 (68 classes) | **no** (dataset and classes differ) | ScanNet needs the user to accept its licence; HM3D labels 68 fine classes here |
| **Fig. 15** collision-check time vs number of Gaussians | linear, > 1 s at 10⁷ | log-log slope 1.03 (≥ 10⁶); **1.3 s at 10⁷**, 2.6 s at 2×10⁷ | **yes** (criterion: slope 0.8–1.25 and > 1 s at 10⁷) | – |
| Eq. 2–4 r* (collision radius, by bisection) | r = 5 m (Table 2, ρ = 1250 m⁻³) | 5.12–5.31 m (Table 2 values, 2.5–10 M Gaussians) | **yes** (within 10%) | closed form checked against scipy |
| Fig. 12 render of the most relevant region | qualitative | runs 1–2 failed (A67, A70); job 17007: 6 usable renders matching the real views; the right region retrieved for 2 of 6 queries (bed, dining table) | **yes** (render); retrieval 2 of 6 | 24-number PCA features (L5) |

**Not reproducible here:** Table 3 (real robot; our simulated competitive ratio is in Part 1), Table 5 (needs the
authors' robot logs with LiDAR ground truth), Table 4 on ScanNet itself (needs the user to accept ScanNet's licence),
Table 4's baselines (ConceptGraphs, HOV-SG, ConceptFusion are separate systems).

**What the reproduction adds:**

1. **The r* cut-off does not speed the collision check up on a GPU** (`fig15.png`, blue vs orange). Selecting the
   Gaussians within r* of the path touches every Gaussian, which costs as much as checking them all. The cut-off pays
   only with a spatial index (a voxel hash or k-d tree, rebuilt once per map update). On the robot's 1 Hz planner the
   brute-force check stays under 1 s up to about 7 M Gaussians; Table 6's maps keep 1–2 M on the GPU, so it fits.
2. **Submapping cuts peak memory by a third, but this house fits the 20 GB card either way.** Between frames the
   map itself holds ~2.5 GB in all three settings (`table6.png`, left); the peaks come from optimising the Gaussians
   on the GPU (gradients, optimiser state, render buffers). Submaps matter for larger spaces than one house.
3. **The 24-number features retrieve the wrong region for nearby words:** "sofa", "bed" and "dining table" all pick
   the same bedroom region (A67). This matches the 3D mIoU of 0.02. It is why our stop rule uses CLIP only to
   propose candidates and lets LLaVA decide.

## New direction: task-fit words on a robot-sized model

**Problem (L7, A64).** For an abstract task ("a place to warm up on a cold evening") the LLM lists likely objects
(couch, radiator, blanket, fireplace). Our stop rule checks each word correctly, but a correct "yes, that is a couch"
still ends the task at a couch. In 00824, 6 of the 13 wrong stops of ours + words were beside such a word.

**Idea (combining two lines of work).** LLM task decomposition (InstructNav, SG-Nav, CogDDN) proposes object words.
Yes/no likelihood scoring by a language model (SayCan's language score; ATLAS's own P(yes) checker) can rate each
word. **We score each proposed word for task fit with a small LLM and drop poor fits before driving.** It costs no
GPU memory: it runs once per task, before the episode, on the CPU.

**Offline check first** (`scripts/task_fit.py`, CPU job 16707, 28 min). Labels: 704 (task, object) pairs from the
written answer rule and the frozen lists of 8 houses (55 answers; 20 "hard" negatives that the LLM itself proposed).
Fit = sigmoid(logsumexp P(yes) − logsumexp P(no)) for *'A person asks a home robot to find "{task}". Would a {obj} be
a good answer? Answer yes or no.'* The cut-off τ is chosen on 00824's labels only (Youden's J).

| model | RAM (bf16) | CPU s per task | AUC, all pairs | AUC vs the LLM's own wrong words | replay, 00824 + 00813: wrong stops removed / successes lost |
|---|---|---|---|---|---|
| LLaVA-OV 7B (Step 4's decomposer) | ~15 GB | 3.5 | 0.98 | 0.76 | 1 / 0 |
| Qwen2.5-3B-Instruct | ~6 GB | 5.5 | 0.76 | 0.66 | 9 / 7 (scores collapse near 0; τ = 0.0002) |
| **Qwen2.5-1.5B-Instruct** | **~3 GB** | **2.4** | **0.93** | **0.70** | **6 / 0** |
| LLaVA-OV 0.5B (the paper's checker) | ~1 GB | 4.0 | 0.70 | 0.46 | 4 / 0 (cannot decompose: answers "sure, ...") |

Wrong stops to remove: 18 (13 in 00824, 5 in 00813).

**Method, frozen before any run** (`data/tasks/00824-Dd4bFSTQ8gi_decomposed_fit.json`): `ours+llm+fit` = the 7B's
words minus those the 1.5B scores below τ = 0.439. It drops the hand-wash dispensers, refrigerator and microwave for
"family meal", vanity / toilet paper / bidet, microwave and refrigerator for "cook", and chair and computer tower for
"work on a laptop". It keeps couch for "warm up" (fit 0.65), so those wrong stops should remain.

**Honest limits.** The 1.5B was chosen after its replay on 00824 + 00813, so those two houses are reported apart and
**the 6 other houses are the test**. Dropping a correct word can cost a success when that object is the nearest answer
(microwave is an accepted answer for "cook" in 5 of the 7 houses). The replay is approximate (a dropped word also
changes the search), so the method is run for real.

**Result:** *(held-out run: jobs 16762 and 16763)*
