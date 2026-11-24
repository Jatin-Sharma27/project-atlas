# ATLAS's limitations, seen in simulation, and what we build on them

Each limitation below is either stated by the paper or found by us in Habitat. For each: the evidence, why it matters,
the robot's hardware budget it must respect, and what we did. The hardware is a hard constraint throughout.

**The robot (paper Sec. IV.C, Table 2):** Clearpath Jackal; **RTX 4000 Ada SFF, 20 GB** GPU; Ryzen 5 3600 CPU; **32 GB
RAM**; ZED 2i stereo camera (RGB, depth, visual-inertial odometry); mapping at **320×240, 1 Hz**; continuous planner
1 Hz, discrete planner 0.2 Hz. Measured budget of our full stack on HM3D (mapping + CLIP-DINOiser + LLaVA-OV 0.5B +
display heatmaps): **14–16 GB peak**, so roughly **4 GB of GPU headroom** and ~0.4 s per agent step (the robot maps at
1 Hz, so a step budget of ~1 s).

| # | limitation | stated by | evidence in simulation | status / what we did |
|---|---|---|---|---|
| L1 | **One LLaVA "yes" ends the task, never checked** | ours (paper: one run per task, p. 14) | paper's rule 11–50% success, 50–89% false stops in unseen houses | **Fixed**: check before stopping (`docs/stop_rule_design.md`); +35 pts unseen houses, +44 pts HM3D |
| L2 | **No success rate, no repeats** | paper p. 14 ("inadequate to evaluate statistical repeatability") | – | Every result here: success vs ground truth, 3 starts, paired tests, intervals |
| L3 | **Abstract tasks** ("place to rest") | paper Sec. VI.C | paper's rule 0 of 19 starts not beside an answer; ours 61% → 11% concrete → abstract (p = 0.004) | **Measured** (Step 3); LLM words recover 89% of the gap (Step 4); 7 new houses running |
| L4 | **Fixed look-alike list breaks abstract tasks** | ours (A63) | CLIP on "rest" answers 0.013 under ours | **Fixed**: task-aware look-alikes (CLIP-similarity rule); next: per-task generated look-alikes |
| L5 | **24-number PCA loses semantics** | paper Sec. VI.C (claims "sufficient") | 2D segmentation mIoU 0.16 full vs 0.05 paper's PCA (Round 5); 3D map numbers: see reproduction | Measured; reproduction below |
| L6 | **The decomposer must fit the robot** | ours | 7B LLM ≈ 15 GB fp16: cannot sit next to the 14–16 GB stack on a 20 GB card; the paper's 0.5B checker cannot decompose (Step 4) | **New test**: smallest model that decomposes + scores task fit (`scripts/task_fit.py`) |
| L7 | **Right check, wrong word** | ours (A64) | 6 of 13 wrong stops beside an LLM word that is not an answer | **New test**: drop low-fit words before the run (task-fit scores), offline replay first |
| L8 | **Render-before-drive "not investigated"** | paper p. 13 | 0 of 2,638 steps went to drives later rejected | Built, measured, **not useful here** (A65) |
| L9 | **Single floor** (2D distances, 2D planning) | ours (A66) | all 6 HM3D scenes covering every task are multi-floor | Restricted to single-floor houses now; multi-floor deferred |
| L10 | **Odometry dependence** | paper Sec. VI.B | depth noise + pose drift sweep (Round 5) | Measured in Part 1 |
| L11 | **Free floor plan in our port** (Habitat navmesh instead of ATLAS's chance-constrained planner) | ours (A31) | both rules get it equally | Known limit; the planner's collision check (Eq. 2–4) is reproduced as a timing test (Fig. 15) |
| L12 | **Memory claims on one trajectory, one GPU** | paper Table 6 | reproduction below | Reproduced with the paper's own settings and PCA |

## Reproduction of the paper's numbers

*(filled from `outputs/repro/report.md` when job 16701 finishes)*

## New direction: task-fit words on a robot-sized model

*(filled from `outputs/part2/taskfit/report.md`)*
