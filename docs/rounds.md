# Test rounds

## The project in one page (how the rounds link up)

**Part 1: reproduce ATLAS, find where it breaks, make it stop reliably (Rounds 1–7, closed 23 Nov 2026).**
Each round answered one question, and its answer raised the next question:

| round | question | answer | which led to |
|---|---|---|---|
| 1 | Does ATLAS run without ROS, in Habitat? | Yes: "found" the TV, but 4–5 m away, on one LLaVA "yes" | Is that stop trustworthy? |
| 2 | Is the stop reliable? | No: the same run now ends "not found"; CLIP flags dark rectangles as "tv" | Walk up and check before stopping |
| 3 | Does approach-and-verify fix it? | The mechanics work, but a whole-image question confirms the sofa | We need ground truth to score anything |
| 4 | Our stop rule vs the paper's, scored against ground truth | Ours better (58% vs 33%), but our own scoring had flaws | Fix the scoring, then ablate |
| 5 | Fixed scoring, ablations, noise, map reuse | Apartment 83% vs 25%; both parts of the rule matter; robust to noise; reuse saves 54% of steps | But the rule was designed in this house |
| 6 | Does it hold in an unseen house? Would a bigger checker help? | 67% vs 50% (after a label fix); LLaVA 7B is no better than 0.5B | Is the gain real or chance? |
| 7 | Statistics + two more unseen houses | +35 points over all unseen houses, p = 0.0002 | Remaining errors: look-alike objects |
| wrap-up | How do our runs score on ATLAS's *own* metric? | Competitive ratio 0.44–0.91 vs the paper's 0.59 (real robot) | Part 1 closed; see "Part 1 summary" below |

**Part 2: give ATLAS a capability its authors say it lacks (Round 8 on).** The paper's limitations (Sec. VI.C) say
abstract tasks such as *"find a place to rest"* fail because the compressed CLIP features cannot represent them, and
that rendering views of relevant places for the user was *"not investigated"* (p. 13). Part 2 tests both on HM3D, the
dataset the paper itself uses (scene 00824, Table 6). Part 1's reliable stop rule becomes the verifier for Part 2.

---

Each round = a fixed code version (git tag `roundN`) + its outputs in `outputs/roundN/`. Rounds re-run the same
reference test (apartment_1, task "tv", seed 0) so results are comparable, plus any new tests.

## Round 1: first end-to-end demo (29 Oct 2026)

- **Code:** git tag `round1`. ROS-free ATLAS port, refit 24-d PCA, navmesh follower + nearest-unseen explorer, LLaVA stop on a single "yes".
- **Study guide:** https://claude.ai/artifact/8g52e1P9PF4BohxEoDq7gT (private page)
- **Outputs:** `outputs/round1/apartment_1_tv_s0.mp4` (+ `.json`, `_final.jpg`, `sheet_tv.jpg`)
- **Result:** "found" TV at step 436 (VLM yes), path 14.5 m, 110 map updates, 5 submaps, 263 s, 6.45 GB peak GPU.
- **Problems seen:** stuck ~216 steps at a scan hole (A32); VLM flipped "no" (step 432) → "yes" (436) (A33);
  stopped 4–5 m from the TV wall; heatmap peaks on sofa/coffee table (A30); navmesh = privileged floor plan (A31);
  "through walls" unconfirmed.

## Round 2: robustness fixes (29 Oct 2026)

- **Code:** git tag `round2`. Stuck detection (no progress for 20 steps → drop goal); stop needs 2 consecutive
  VLM "yes"; every VLM query logged with the image it saw + triggering pixels; per-step Habitat collision flag and
  wall-crossing check logged; start position recorded.
- **Reference test:** apartment_1, "tv", seed 0, same start as Round 1 ([0.94, −1.52, −2.02]) → `outputs/round2/`.
- **Result: not found** (450 steps, max). Path 14.0 m, 113 map updates, 5 submaps, 262 s, 6.51 GB.
  VLM asked 3 times, all "No": steps 36 (sofa area), 68 (lampshade, relevancy 0.998), 420 (painting).
  Stuck detector fired 16× from step 202. Collisions 0; 5 corner-cutting flags at doorways.
- **What we learned:**
  - Round 1's success hinged on a single, unreliable "yes".
  - The Round 1 "stuck at a scan hole" explanation was wrong: the agent runs out of goals and spins (A34).
  - CLIP flags dark rectangles (lampshade, painting) as "tv"; LLaVA rejects them (A35).
  - "Through walls" = camera clipping on overhangs/corners, not navmesh violations (A36, A37).

## Round 3: approach-and-verify (29 Oct 2026)

- **Code:** git tag `round3`. Relevant pixels (full 512-d features, > 0.6, ≥ 0.3% of the frame) → their 3D spot from
  depth → walk to within 1.5 m → turn to face it (±15°) → ask the VLM, 2 consecutive "yes" from two viewpoints.
  "No" → spot rejected (red ×). No goals left → re-check the most relevant remaining spot, else end "not found".
  Top-down map: magenta star = spot being checked.
- **Reference test:** same as Rounds 1–2 → `outputs/round3/`.
- **Result: "confirmed" after 39 steps, 0.25 m**, 16.5 s, 4.58 GB. Candidate = the sofa; VLM "yes" at 1.5 m and 1.2 m.
- **What we learned:** the verification mechanics work, but the question is about the whole image, so the run ends on an
  ambiguous far-away dark rectangle (maybe the TV, half hidden behind the clipped lampshade) while the agent stands at
  the sofa (A38). We can't score this without ground truth (A39).

## Round 4: our contribution, a reliable stop + measured map reuse (13 Nov 2026)

**Goal:** go beyond reproducing ATLAS. Turn what Rounds 1–3 discovered into a fix, and measure it against ground truth.

**Ground truth (A40):** targets hand-labelled in apartment_1 (`data/targets/apartment_1.json`): tv, sofa, plant ×2,
dining table. Success = the agent says "found" AND ends within 2 m of a real instance.

**Part 1: reliable stop ("ours" vs the paper's rule):**
- Contrastive CLIP: score the task against indoor confusers, not just "background" (A44).
- Walk to the candidate along the line of sight it was seen from (A42).
- Ask LLaVA about a crop covering ~3 m around the candidate (A41, A43), P(yes) > 0.5, two viewpoints.
- Paper rule kept for comparison: relevant pixel within 2.5 m → whole-image LLaVA → first yes stops.

**Part 2: one map, many tasks:** TV → plant → dining table on one map, vs each task from scratch from the
same position (scripts/run_sequence.py).

**New measurements:** LLaVA as P(yes) + two heatmaps ("where": P(yes) per window; "why": occlusion evidence), CLIP
accuracy at the real target, candidate precision, LLaVA accuracy / false yes, success / false stop / miss, SPL,
path ratio, first-seen step, coverage, timing. Video now has 3 panels: camera | CLIP | LLaVA, and real targets on the map.

**Design choices measured offline first** (`outputs/round4/diag/`): contrastive CLIP (A44), crop question (A41),
crop context 3 m (A43).

**Runs:** evaluation = 4 targets × 3 starts × 2 rules (job 12875, `outputs/round4/eval/`);
sequence = 2 starts × (reuse + scratch) (job 12876, `outputs/round4/sequence/`).

**Results (preliminary: scoring flaws found in them, A46/A47):** success paper 33% vs ours 58%; false stops 67% vs
25%; ours missed 17% because it rejected the real TV when it looked from too close (A47). The sequence job was
cancelled after the reuse bug (A47-2) showed up.

## Round 5: fixed scoring, an unseen labelled house, ablations, noise (13 Nov 2026)

**Changes:** verify from 2.5 m, two looks with a 10° turn, mean P(yes), then a final approach to 1.2 m (A47, A48);
distance to the object's footprint; shortest path minus the 2 m radius (A46); whole-map best-spot search (A47).

**Runs:** apartment, 4 methods (paper, ours, ours w/o contrastive CLIP, ours w/o crop check) × 4 targets × 3 starts;
MP3D house 17DRP5sb8fy (dataset labels, never used for tuning) × 6 targets; ours under medium/high depth + pose noise;
map reuse; a labelled segmentation benchmark (full CLIP vs the paper's PCA-24 vs our refit PCA).

**What went wrong:** one crash killed 38 apartment episodes (A49: fixed, finished in Round 6); Habitat's MP3D boxes
were wrong, so the MP3D scores were wrong (A50: fixed, re-run in Round 6); seeds 0 and 1 share a start (A51); one
plant was missing from our labels (A52).

**Results (re-scored):**
- Apartment success: paper **25%**, ours **83%**, w/o contrastive 58%, w/o crop check 75%. Both parts of our stop
  rule matter; contrastive CLIP the most.
- Noise: ours keeps 83% (medium) and 92% (high) success.
- Map reuse: same success (83%), later tasks take **54% fewer steps**.
- Segmentation (mIoU / pixel accuracy): full 512-d 0.16 / 43%, paper's PCA-24 0.05 / 17%, our PCA-24 0.07 / 35%,
  our PCA-48 0.11 / 38%. The compression the paper uses costs most of CLIP's accuracy; refitting it on indoor images
  recovers part of it.

## Round 6: fair test in the unseen house + does a bigger checker help? (13 Nov 2026)

**Runs (job 13008, 1.7 GPU-h):** finish the apartment comparison; MP3D re-run with corrected labels and 3 distinct
starts (paper vs ours, 6 targets × 3 starts); every logged LLaVA question (410) re-asked to LLaVA-OneVision 0.5B (the
paper's) and 7B on identical images; ours live with 7B in the MP3D house.

**Results:**
- **Unseen MP3D house: success paper 44% → ours 61%, false stops 56% → 39%.** Ours wins on sink and toilet (0% → 67%),
  ties on chair, TV and bed, loses on sofa (33% → 0%: all three ours runs confirmed something ~2.8 m from the sofa).
  SPL is equal (0.23 vs 0.22) because ours keeps searching after rejecting a candidate.
- **A 14× bigger checker doesn't separate right from wrong candidates better:** crop AUC 0.75 (0.5B) vs 0.76 (7B),
  both say "yes" to ~55% of wrong candidates. 7B is better calibrated on whole images, not more discriminative.
- **Live:** 7B ran out of GPU memory after 8 episodes; in those 8 every decision was identical. Counterfactual over all
  54 logged episodes: 45 identical, 6 borderline, 1 better, 1 worse, 1 unknown (A53).

**Takeaway:** the remaining errors come from *what* the agent asks about (CLIP's candidates, the crop) more than from
the size of the model answering; the stop rule (contrastive CLIP + crop check) is what moved the numbers.

**Figures:** `outputs/plots/` – outcomes, per_target_mp3d, vlm_replay, counterfactual_7b, noise, sequence,
segmentation, llava_calibration, clip_detector, timeline_tv.

## Round 7: is the gain real? Statistics, the sofa failures, two more houses (13 Nov 2026)

**1. Sofa failures (A54):** two different problems. Start 1: both rules stopped at a 2.3 m L-shaped sectional that
MP3D labels "chair" → relabelled sofa, re-scored, shortest paths recomputed. Starts 0/2: ours confirmed white lounge
armchairs → a real failure. MP3D now: paper **50%**, ours **67%**.

**2. Statistics (`scripts/stats.py`):** Wilson 95% intervals per method; paired difference with a cluster bootstrap
(starts closer than 1 m count as one); exact McNemar test. The MP3D gain alone (+17%) was not significant (p = 0.45),
so more unseen houses were needed.

**3. Two more labelled houses (A55):** ReplicaCAD layouts apt_0 and apt_3 (furniture = named objects with exact poses,
navmesh rebuilt with the furniture). Targets fixed before running: tv, sofa, chair, plant, table, bike; the desk monitor
does not count as a TV. Agent unchanged. Jobs 13013 + 13021 (3.1 GPU-h; A56).

**Results:**

| house | paper | ours | ours − paper [95%] | p |
|---|---|---|---|---|
| Apartment (used to design the rule) | 25% | 83% | +58% [+23, +92] | 0.016 |
| MP3D 17DRP5sb8fy (unseen) | 50% | 67% | +17% [−11, +44] | 0.45 |
| ReplicaCAD layout A (unseen) | 44% | 89% | +44% [+22, +67] | 0.008 |
| ReplicaCAD layout B (unseen) | 11% | 56% | +44% [+11, +74] | 0.021 |
| **All unseen houses** (54 pairs) | | | **+35% [+18, +51]** | **0.0002** |

- In ReplicaCAD ours is also more efficient (SPL 0.42 vs 0.32 and 0.25 vs 0.08): the paper's rule stops early on wrong
  objects and gets nothing.
- Where ours still fails: sofa (50%: confirms other furniture), TV (17%: the wall-mounted desk monitor fools both
  rules), and three "misses" in layout B (out of steps; two ended within 1.3 m of a chair without confirming it).

**Takeaway:** across three houses never used for tuning, our stop rule beats the paper's in every house, by 35 points
on average, and the difference is very unlikely to be chance (p = 0.0002). The remaining errors are look-alike objects
(armchair ↔ sofa, monitor ↔ TV), which neither a larger checker (Round 6) nor the paper's rule handles.

**Figures:** `outputs/plots/effects.png` (gain per house with intervals), `outcomes.png` (4 houses, Wilson intervals),
`per_target_replicacad.png`; label checks in `outputs/round7/labels/`; videos `outputs/round7/apt_*/*_s0_*.mp4`.

---

## Part 1 summary (closed 23 Nov 2026)

**Question:** ATLAS decides a task is done when one LLaVA answer says "yes" (paper Sec. III.C, "Task termination
criteria"). The paper never measures how often that stop is right: each real-robot task ran once (paper p. 14). How
reliable is it, and can it be made reliable?

**Answer:** not reliable (the paper's rule succeeds 11–50% in the unseen houses, mostly by stopping at the wrong
object). Our stop rule (contrastive CLIP + a 3 m crop check from two viewpoints + final approach) raises success by
**+35 points [+18, +51] over three unseen houses, p = 0.0002**.

**Final table** (`python scripts/part1_summary.py` → `outputs/part1/summary.md`; figure `outputs/plots/competitive_ratio.png`):

| house | method | episodes | success | false stop | SPL | competitive ratio SP/PL (mean; successes with a defined ratio) |
|---|---|---|---|---|---|---|
| Apartment (design house) | paper | 12 | 25% | 75% | 0.00 | – (0 of 3) |
| | ours | 12 | **83%** | 17% | 0.65 | 0.91 (5 of 10) |
| MP3D 17DRP5sb8fy (unseen) | paper | 18 | 50% | 50% | 0.25 | 0.75 (3 of 9) |
| | ours | 18 | **67%** | 33% | 0.24 | 0.44 (7 of 12) |
| ReplicaCAD apt_0 (unseen) | paper | 18 | 44% | 56% | 0.32 | 0.67 (6 of 8) |
| | ours | 18 | **89%** | 11% | 0.42 | 0.48 (14 of 16) |
| ReplicaCAD apt_3 (unseen) | paper | 18 | 11% | 89% | 0.08 | 0.69 (2 of 2) |
| | ours | 18 | **56%** | 28% | 0.25 | 0.46 (10 of 10) |
| ATLAS paper, real robot (Table 3) | | 6 runs | – | – | – | 0.59 |

**Reading the competitive ratio (ATLAS's own metric, added at the wrap-up).**
- Our successful runs drive 0.44–0.48 of the ideal path in the unseen houses, a bit below the paper's 0.59 on a real
  robot. That is expected: our rule *keeps searching* after rejecting a wrong candidate, and every rejection costs
  path.
- The paper's rule has a higher ratio on its successes, but only on few, easy ones. Half of its 22 successes
  (11) started with the target already within reach, so they have no ratio at all; in the apartment all 3 did. It
  succeeds when the first thing it sees is right, and otherwise stops at the wrong object (false stops 50–89%).
- So the two metrics measure different things: the ratio says how direct a *successful* path was; success says how
  often the robot stopped at the right thing. ATLAS reports only the first; Part 1 shows the second is where it breaks.
- Caveat (A57): our shortest path is an approximation that is sometimes too long, so 9 of 47 ratios hit the 1.0 cap.

**Open threads, each with a final verdict:**

| thread | verdict | evidence |
|---|---|---|
| Look-alike objects (armchair → sofa, desk monitor → TV) | **Known limitation, measured** | Sofa 50%, TV 17% in ReplicaCAD; ~55% of wrong candidates still get "yes" from LLaVA; a 14× bigger LLaVA doesn't separate them better (AUC 0.75 vs 0.76, Round 6) |
| Navmesh = free floor plan (A31) | **Known limitation** | Both rules use it equally, so the comparison is fair; it makes the absolute numbers optimistic. Future work |
| LLaVA 7B ran out of memory live (A53) | **Closed** | Counterfactual over all 54 logged episodes: 45 identical decisions, 1 better, 1 worse |
| Full Matterport3D | **Closed: not pursued** | ATLAS doesn't use MP3D; HM3D (which it does use) replaces it in Part 2 |
| HM3D | **Moved to Part 2** | Downloads verified available (23 Nov); first scene = 00824, the one the paper used |
| Shortest-path approximation (A57) | **Moved to Part 2** | Fixed properly for HM3D; Part 1 ratios reported with the caveat |

**Metrics used in Part 1, where each comes from, and why:**

| metric | source | why we used it |
|---|---|---|
| Competitive ratio SP/PL | ATLAS paper, Sec. IV and Table 3 | The paper's own navigation metric, so our numbers sit next to theirs |
| Success (said "found" and within 2 m of a real instance) | Anderson et al. 2018, *On Evaluation of Embodied Navigation Agents* (success radius) | ATLAS never measures whether a stop is right; this is the gap we tested |
| SPL (success weighted by path length) | Anderson et al. 2018 | Standard way to combine success and path efficiency in one number |
| False stop (said "found" but no real object within 2 m) | Ours | Counts exactly the failure the paper's rule shows |
| CLIP / LLaVA AUC | Standard ROC analysis (e.g. Fawcett 2006) | Separates "is the checker discriminative" from "where is the threshold" |
| mIoU, pixel accuracy | ATLAS Table 4 (following HOV-SG, their ref. [9]) | The paper's own map test; showed what the 24-number compression costs |
| Wilson 95% interval | Wilson 1927 | Honest intervals at small n and at 0% / 100% |
| Cluster bootstrap of the paired difference | Efron & Tibshirani 1993; clusters = start positions (A51) | Same episodes for both rules; starts closer than 1 m are not independent |
| Exact McNemar test | McNemar 1947 | Paired yes/no outcomes on identical episodes |

**Part 1 at the challenge's 1 m radius (added 28 Nov, no new runs; `python scripts/rescore_radius.py` ->
`outputs/stats/radius.md`).** Same saved end points, 1 m instead of 2 m. Over the three unseen houses: paper's rule
6/54 = 11%, ours 21/54 = 39%, 17 vs 2 discordant, McNemar p = 0.0007 (at 2 m: 35% vs 70%, p = 0.0002). The gain holds
at 1 m in both ReplicaCAD layouts (11 -> 56%, 0 -> 50%). It does not in the MP3D house (paper 22%, ours 11%, 0 vs 2,
p = 0.5) and the apartment scores 0 for both: in those rounds ours confirmed from about 1.5-2.5 m and did not yet
drive up to the object (the final approach came later, A48). The official ObjectNav runs (0.1 m to a view point) are
the strict test.

**What Part 2 inherits from Part 1:** the stop rule (as the verifier of whatever the robot finds), the ground-truth and
label-check pipeline, the paired statistics, the competitive ratio, and the logging / 3-panel video tooling.

**Frozen state:** git tag `part1-final`; outputs in `outputs/round4`–`round7`, `outputs/stats`, `outputs/part1`,
figures in `outputs/plots`.


---

# Part 2: abstract tasks on HM3D

Plan (agreed 23 Nov): Step 0 HM3D + label check → Step 1 unchanged port on concrete targets → Step 2 freeze the
abstract task list → Step 3 measure where original ATLAS fails → Steps 4–5 the new parts (only on go-ahead).

## Step 0: HM3D on the cluster, ground truth for the paper's scene (23 Nov 2026)

HM3D v0.2 (minival + val, 5.9 GB) downloaded in the browser (the links need a Matterport login, A60) and streamed
into `/scratch` through short CPU jobs (the login node had lost the shared file system, A59). `scripts/label_hm3d.py`
measures every object from rendered pixels, because habitat-sim's per-object boxes are unusable here, the same defect
as MP3D in Round 6 (A61). **00824** (the scene of the paper's Table 6): 393 objects, 386 seen from the walkable area,
72 categories, 1 floor, 78.7 m²; spot check 17 of 18 markers on the right object, 1 never visible.
Pictures: `outputs/part2/step0/00824-Dd4bFSTQ8gi_{boxcheck,semantic}.jpg`.

## Step 1: the unchanged Part 1 port on HM3D 00824 (23 Nov 2026)

**Question:** does the port behave sanely on the paper's own HM3D scene before anything new is added?
**Design (fixed before running):** targets sofa, bed, toilet, sink, refrigerator, dining table (each present);
3 distinct starts; paper's stop rule vs ours; no tuning on HM3D. Job 15915 (46 min). A first run (15906) was redone:
two seeds shared a start and the "target in view" check was wrong on HM3D (A62); its headline was 7/18 vs 13/18.

| | Paper's rule | Ours | source |
|---|---|---|---|
| success (2 m) | 3/18 = 17% [6–39%] | **11/18 = 61% [39–80%]** | Anderson 2018; Wilson 1927 |
| wrong stops | 14 | 4 | Part 1 |
| out of steps | 1 | 3 | Part 1 |
| SPL | 0.02 | 0.39 | Anderson 2018 |
| competitive ratio SP/PL (successes) | 0.26 (1 of 3) | 0.73 (8 of 11) | ATLAS Table 3: 0.59 (real robot) |
| peak GPU memory | 13.9 GB | 14.4 GB | ATLAS Table 6, this scene: 9.68 GB (mapping only; ours also holds CLIP + LLaVA) |
| target ever in view | 14/18 | 15/18 | Part 1 diagnostic |

**Ours − paper: +44 points [+22, +67]**, 8 episodes only ours got right vs 0 only the paper's, exact McNemar
p = 0.008 (18 clusters).

**How episodes ended** (`outputs/plots/part2_step1_outcomes.png`): the paper's rule mostly **stops short**: in 8 of
its 15 failures the target was on screen but the robot said "found" from 2–6 m away and never drove up to it; 6 more
were stops at the wrong thing. Ours fails differently: 3 wrong objects (kitchen counter taken for a dining table or a
sink; a podium step for a refrigerator), 3 out of steps (toilets in the far bathrooms), and 1 stop behind the kitchen
counter with the sink in view but out of reach (3.85 m).

**Per target** (`part2_step1_per_target.png`): ours 100% on bed and sofa, 67% dining table, 33% on refrigerator, sink
and toilet; the paper's rule 0–33% everywhere.

**Takeaway:** on the paper's own scene the Part 1 result holds and is larger (+44 vs +35 points on Part 1's unseen
houses), and our successful paths are more direct than the paper reports for its robot (0.73 vs 0.59). What is left
for ours is mostly small targets in far rooms and kitchen look-alikes. This is the baseline Step 3 will break down.

Files: `outputs/part2/step1/report.{md,json}`, `episodes.csv`, videos `*_s0_*.mp4` (3 panels: camera, CLIP
heatmap, LLaVA evidence + map + timeline); `python scripts/part2_step1_report.py`.

## Step 2: the abstract task list, fixed before any run (24 Nov 2026, approved as drafted, frozen)

**Why fix it first:** if the tasks or their accepted answers were chosen after seeing runs, any result could be
tuned. So the list, the accepted answers (by HM3D object id) and the success rule are written down here and in
`data/tasks/00824-Dd4bFSTQ8gi_abstract.json` before a single abstract episode runs.

**Where the idea comes from:** the paper's limitations (Sec. VI.C, p. 17): *"specific tasks such as 'find a bench'
are well-defined in semantics, whereas a more abstract task like 'find a place to rest' may require further
reasoning ... LLMs may be necessary to decompose the tasks."*

**Rules:** each task is a noun phrase, so the existing prompts read naturally ("Is there a place to rest in this
image?"); no task names its answer; answers are judged from the category alone, from the Step 0 label list;
success = stop within 2 m of any accepted answer (Step 1's rule). Starts depend only on the seed, so each task
shares its 3 starts with its concrete twin from Step 1, a direct "same start, abstract vs concrete" comparison.

| task | accepted answers (00824) | not accepted (judgement calls) | concrete twin (Step 1) |
|---|---|---|---|
| place to rest (the paper's example) | 3 beds, 3 couches, 2 sofa chairs, cushioned bench | dining/desk chairs, stools | sofa, bed |
| place to wash your hands | 3 sinks (kitchen, 2 bathroom) | | sink |
| place to keep food cold | refrigerator | the cupboard above it | refrigerator |
| place to eat a family meal | dining table | kitchen counter with 2 stools | dining table |
| place to use the bathroom | 2 toilets | | toilet |
| place to cook dinner | stove, oven, microwave | | none |
| place to work on a laptop | desk (in a bedroom) | dining table | none |
| place to warm up on a cold evening | fireplace | | none |

**Predictions written before running (to check in Step 3):**
1. Our contrastive CLIP (Round 4) adds a fixed list of "confuser" words, among them *sofa*, *bed* and *table*.
   For "place to rest" the confusers ARE the answers, so pixels on a bed or couch are pulled to the confuser
   class and the heatmap should go dark on exactly the right objects. The same applies, more weakly, to *table*
   for the family meal and the laptop. Expect ours to lose more from concrete → abstract than the paper's rule.
2. The paper's rule asks LLaVA about the whole view; abstract phrases are easier to say "yes" to ("a place to rest"
   fits any room with a chair), so expect even more early stops than its 8 stop-shorts in Step 1.
3. Single-answer tasks in far rooms (laptop → desk in a bedroom; fireplace) should be the hardest for both.

**Step 3 plan (needs GPU, ask first):** the unchanged agent, paper's rule vs ours, these 8 tasks × 3 starts
(offset 10), 400 steps: 48 episodes, about 60–70 min on one 24 GB slice. Also before running (CPU): check each
accepted answer is reachable within 2 m of the walkable area.

**Reachability (checked 24 Nov on CPU, before any run; `scripts/check_answers_reachable.py` →
`outputs/part2/step2/reachability.json`):** all 22 accepted objects have walkable floor within 0.42 m and are
reachable from all 3 starts, so every task is possible. Two starts begin close to an answer: start 3 is a 1.9 m walk
from the oven ("place to cook dinner") and 2.4 m from a sofa chair ("place to rest"). These stay, because the list
is frozen, and the Step 3 report will flag them (as A58 did for Part 1's starts within reach).

## Step 3: where the unchanged agent fails on abstract tasks (24 Nov 2026)

**Question:** with nothing changed, how do the paper's rule and ours do on the 8 frozen abstract tasks, and how much
does the wording alone cost compared with the concrete word from the same start?
**Design:** fixed in Step 2. Job 16287 (~72 min): 8 tasks × 3 starts × 2 rules = 48 episodes, 400 steps.

| | Paper's rule | Ours | source |
|---|---|---|---|
| success (2 m to any frozen answer) | 4/24 = 17% [7–36%] | 4/24 = 17% [7–36%] | Anderson 2018; Wilson 1927 |
| … of which started within reach (A58) | **all 4** | 2 | shortest walk < 0.5 m |
| success on the other 19 starts | **0/19** | 2/19 | |
| wrong stops / out of steps | 20 / 0 | 12 / 8 | Part 1 |
| competitive ratio SP/PL (successes) | none defined | 0.62 (2 of 4) | ATLAS Table 3: 0.59 |
| peak GPU memory | 15.3 GB | 14.7 GB | ATLAS Table 6: 9.68 GB (mapping only) |

Ours − paper: 0 points [−17, +17], 2 episodes each way, McNemar p = 1.0. **The +44 point lead from Step 1 is gone.**

**The cost of the wording, same start and rule** (Step 1 twin; "place to rest" pairs with both sofa and bed):

| rule | concrete word | abstract phrase | difference | McNemar |
|---|---|---|---|---|
| Paper's | 17% | 28% | +11 [0, +32] | p = 0.5 (only from starts within reach) |
| Ours | **61%** | **11%** | **−50 [−75, −20]** | **p = 0.004** (9 lost, 0 gained, 18 pairs) |

The paper states abstract tasks are harder (Sec. VI.C) but does not measure it; here, for our agent, saying "place
to wash your hands" instead of "sink" costs 50 points from identical starts.

**Checking Step 2's written predictions:**
1. **Confirmed, strongly.** Mean CLIP relevancy on visible answers for "place to rest": ours **0.013** vs the paper's
   plain CLIP 0.417, and vs 0.692 when ours was asked for "sofa" / "bed". Our confuser list contains the answers, so
   beds and couches go dark (`outputs/plots/part2_step3_clip.png`; the video `*_rest_s0_ours.mp4` shows a dark map
   with beds in view and LLaVA never asked). All 3 "rest" episodes run out of steps, two of them 0.6–0.9 m from a
   bed or couch. Recorded as A63.
2. **Partly.** The paper's rule did not stop short more often (3, vs 8 in Step 1); it stopped at **non-answers**
   instead: 17 of its 20 failures, e.g. all 3 "place to keep food cold" episodes stopped 3.7–7.4 m from
   the fridge on an LLaVA "yes". Abstract phrases are easy to say "yes" to anywhere roughly right.
3. **Confirmed.** Laptop → the desk in a bedroom: 0 of 6 for both rules; the fireplace: only ours, once, from the
   start nearest the living room.

**Where each rule fails** (`outputs/plots/part2_step3_outcomes.png`, `part2_step3_tasks.png`): the paper's rule
says "found" at the wrong place (17 of 20). Ours fails three ways: the CLIP blind spot above ("rest"), LLaVA
accepting the right room but not the right object (fridge, toilet, sink stops 3–9 m away), and running out of steps
on far single answers (laptop, fireplace). Toilets: 0 of 6 for both, and the toilet was never once seen.

**Takeaway, and what Step 4 must do:** the unchanged ATLAS (paper's rule) has no real abstract-task ability here (0
of 19 starts not already beside an answer), and our Part 1 improvements stop helping, because they assume the task
names one object. A fix has to (a) turn the phrase into concrete object words before CLIP sees it (the
decomposition the paper suggests), (b) keep those words out of the confuser list, and (c) let LLaVA check an object,
not a vibe. Steps 4–5 wait for the go-ahead.

Files: `outputs/part2/step3/report.{md,json}`, `episodes.csv`, videos `*_s0_*.mp4`, final frames;
`python scripts/part2_step3_report.py`.

## Step 4: LLM decomposition (24 Nov 2026; method fixed before the full run)

**Idea (paper Sec. VI.C):** "LLMs may be necessary to decompose the tasks into more manageable components." Step 3
showed why: CLIP and LLaVA both work on object names, and the abstract phrase gives them none.

**Method, three changes and nothing else:**
1. **Words, once per task, before any run** (`scripts/decompose_tasks.py` → `data/tasks/00824-Dd4bFSTQ8gi_decomposed.json`).
   The language part of LLaVA-OneVision 7B (already on the HPC; same family as the paper's checker) gets only the
   phrase: *"A home robot is asked to find: "<task>". List up to 4 kinds of household objects that would satisfy
   this request, most typical first."* No scene, map or answer list. Words kept as given, including ones that are
   not accepted answers (e.g. meal → dining table, kitchen counter, refrigerator, microwave): that is the method's
   real risk and is measured, not edited. The paper's own 0.5B checker was tried too and mostly could not do it
   ("Sure, here are…", lost words; rest → bed, table, desk, chair).

   | task | 7B words |
   |---|---|
   | place to rest | bed, couch, chair, ottoman |
   | place to wash your hands | sink, soap dispenser, paper towel dispenser, hand sanitizer dispenser |
   | place to keep food cold | refrigerator, freezer, icebox, cooler |
   | place to eat a family meal | dining table, kitchen counter, refrigerator, microwave |
   | place to use the bathroom | toilet, bathroom vanity, toilet paper, bidet |
   | place to cook dinner | oven, stove, microwave, refrigerator |
   | place to work on a laptop | desk, chair, table, computer tower |
   | place to warm up on a cold evening | couch, radiator, blanket, fireplace |

2. **CLIP scores the words.** Each word gets its own text class; ATLAS reads "column 1 of the softmax" as the task
   in four places, so column 1 becomes the sum over the words (`atlas_sim/semantics.py`, `_MergedF`; one word =
   unchanged, unit-tested in `tests/test_merged_softmax.py`). The ATLAS map, regions and planner are untouched.
   **Confusers (fixes A63):** a confuser is dropped if it is an answer word or means the same thing. "Same" is set
   from CLIP's own text similarity: same thing, two names ≥ 0.96 (sofa~couch 0.98, cushion~pillow 0.96); different
   things ≤ 0.94 (table~dining table 0.94, table~desk 0.92, sofa~bed 0.87) → cut at 0.95. Dropped: rest → bed,
   chair, sofa; meal → table; work → chair, table; warm → sofa; none elsewhere.
3. **LLaVA is asked about the objects**: "Is there a bed, couch, chair or ottoman in this image?"

**Smoke test** (rest, start 1, both rules): CLIP relevancy on the visible answers 0.46 (Step 3, ours: 0.013), the
couch lights up and both rules succeed. That start is within reach of a couch, so it proves only that it runs.

**Comparison (fixed now):** paper+LLM and ours+LLM, the 8 tasks × the same 3 starts (48 episodes,
`hpc/part2_step4.sbatch`). Paired with Step 3 (same rule given the phrase: what the decomposition adds) and with
Step 1 (concrete twin: how much of the gap it closes). Starts within reach of an answer reported separately (A58).

### Step 4 results (job 16458, 48 episodes, 64 min; full report `outputs/part2/step4/report.md`)

![](../outputs/plots/part2_step4_gain.png)
![](../outputs/plots/part2_step4_tasks.png)
![](../outputs/plots/part2_step4_outcomes.png)

| | Paper's rule, phrase | Paper + LLM words | Ours, phrase | **Ours + LLM words** | source |
|---|---|---|---|---|---|
| success | 4/24 = 17% [7–36%] | 4/24 = 17% [7–36%] | 4/24 = 17% [7–36%] | **9/24 = 38% [21–57%]** | 2 m, Anderson 2018; Wilson 1927 |
| success, starts not within reach | 0/19 | 0/19 | 2/19 | **5/19** | A58 |
| SPL | 0.00 | 0.00 | 0.07 | **0.25** | Anderson 2018 |
| competitive ratio SP/PL | – | – | 0.62 (2) | **0.95 (5)** | ATLAS Table 3: 0.59 |
| CLIP at visible answers | 0.53 | 0.75 | 0.32 | 0.60 | Part 1 diagnostic; A63 |
| peak GPU memory (GB) | 15.3 | 16.4 | 14.7 | 15.5 | ATLAS Table 6: 9.68 (mapping only) |

Paired (clusters = task × start, cluster bootstrap; exact McNemar):
- **ours + words vs ours + phrase: +21 pts [−4, +46], 7 episodes won vs 2 lost, p = 0.18.** Direction clear, 24 pairs too few to call it.
- ours + words vs paper + words: +21 pts [0, +42], 6 vs 1, p = 0.13.
- paper + words vs paper + phrase: **identical** (0 vs 0). The same 4 episodes, all from starts within reach of an answer.
- **Gap closed (tasks with a concrete twin): ours 11% (phrase) → 56% (words) vs 61% (concrete word) = 0.89 of the gap.**
  Per start, ours + words ends exactly like ours on the concrete word for wash, cold and meal (`✗✗✓`, `·✓✗`, `✓✓✗`), and
  matches it on rest (`✓✓✓`). For the paper's rule the ratio is undefined: its concrete twin (17%) is *below* its phrase (28%).

**What it means.**
1. **Decomposition + our stop rule turns abstract tasks back into concrete ones.** Rest went 0/3 → 3/3 (couch ×2,
   sofa chair); cook 1/3 → 2/3 (stove, oven, both from far starts); wash and cold gained the one start the concrete
   word wins. The A63 blind spot is gone: CLIP at the answers went 0.32 → 0.60.
2. **The paper's rule gets nothing from better words.** CLIP improves just as much (0.53 → 0.75), yet the successes
   do not change: its stop is "the first LLaVA yes", and LLaVA already said yes too early (Step 3). Better
   perception does not fix the stop, so the stop is the bottleneck for the paper's agent and the Round 4 fix is a
   prerequisite for the LLM to help.
3. **The new failure is the LLM's own list.** 6 of ours + words' 13 wrong stops (and 2 of paper + words) are beside an
   object the LLM proposed that the frozen list does not accept: a couch for "warm up" (×2, LLaVA P(yes) 0.93/0.95:
   it is a couch, so the check is right and the word is wrong), chairs for "work on a laptop" (×3), a microwave for
   "family meal". The stop rule faithfully checks the words; the words decide which objects are "right". Toilet, work
   and warm are still 0/3 (toilet: still never seen from 2 starts, as in Step 3).
4. Cost: one 7B text call per task (offline here), +0.8 GB peak GPU vs ours (more text classes); map update ≈ 0.28 s.

**Checked against the episode files:** warm s0 final frame shows the agent at the living-room couch with CLIP lit on
it; rest successes are couch/sofa chair by `nearest_answer`; paper's 4 successes are rest s0, s2, meal s1, cook s2,
all within reach (A58 list). The report's "beside a proposed non-answer" class first missed these (it looked only at
the 2 nearest object centres; a fan's centre is nearer than a couch's), then over-matched (towel ~ paper towel
dispenser); final rule: any object centre within 2.5 m whose head noun equals a proposed word's.

**Takeaway → Step 5 candidate.** The words are a guess made blind. The remaining errors are "right check, wrong
object" (couch for warm-up) and "never saw it" (toilet). Both point to choosing among candidates *before* driving
(render-before-drive, Step 5), or ranking the words by how well they fit the request instead of treating all four
as equal answers.

## Step 5: "imagine before driving", checked before running it (24 Nov 2026)

**Idea (paper p. 13, "not investigated"):** before walking to a candidate, render the robot's own Gaussian map from the
spot it would verify from and ask LLaVA about that view; skip the drive when the view is a clear no. Built
(`AtlasMapper.render_view`, `AtlasAgent._imagine`; variants `ours+llm+imagine-log` / `ours+llm+imagine`): the render
uses only the robot's map (holes stay black), and also logs a control (LLaVA on a crop of the current image) and the
render's PSNR against the real camera at the current pose.

**Why it was not run: on our agent there is nothing for it to save.** Measured on Step 4's ours + words episodes
(24 episodes, 2638 steps, 40 candidate approaches), steps from picking a candidate to the first LLaVA look:
27 of 40 within 3 steps (the candidate is usually first seen inside the 2.5 m verify distance), 13 drove > 5 steps,
and **all 13 of those ended confirmed**. Steps spent driving to a candidate that was then rejected: **0 of 2638**.
A gate that skips drives can only lose true answers here. The GPU smoke test (job 16644, cold s0 and warm s0) agrees:
both candidates were within reach when picked, so no imagined view was ever needed.

Why the paper's motivation does not carry over: ATLAS's own rule stops on the first LLaVA yes and never drives to
check (Step 3); our Round 4 rule drives only to ~2.5 m and CLIP triggers within the 5 m depth range, so drives are
short. The costly failures are the opposite kind: a wrong object **confirmed** (couch for "warm up") or the answer
never seen (toilet). Code kept (off by default) for the record; no results claimed from it.

## More scenes, option 1: does "LLM words + our stop rule" hold in other houses? (24 Nov 2026; lists approved as drafted, frozen)

**Scene rule (fixed before any run).** The first rule ("every labelled HM3D val scene with a candidate answer for all
8 tasks") picked 6 scenes (00814, 00815, 00823, 00839, 00862, 00891), **all with 2–3 floors**. The port is single-floor
(success is a 2D distance, the planner and top-down map use one floor), so an answer on the floor above could count
as found. Floors of all 36 labelled scenes were measured from the navmesh (`scripts/scene_floors.py`,
`outputs/part2/scenes/hm3d_val_floors.json`): 10 are single-floor. **Rule used (user's choice, option 1): one floor
holds >= 90% of the walkable area and the scene has answers for >= 5 of the 8 tasks → 7 scenes.** The 6 multi-floor
scenes are option 2 (later; needs floor-restricted starts and a 3D success check).

**Answers.** Drafted by `scripts/propose_answers.py` from each scene's Step 0 labels with the Step 2 rule (exact
category names; the lists and the "not an answer" look-alikes are in the script). Hand review of categories that
matched no list: accepted cooker → cook, l-shaped sofa / circular sofa / sofa seat / sofa set / rocking chair / bed
small → rest, bath sink → wash; rejected bedframe, dog bed, piano bench, shower bench, patio chair, bar chair,
computer chair, highchair, fireplace wall. Answers no start can walk to are dropped and listed per task (00876: all
5 beds; 00848: a bed and a sofa; 00813: one sink and one toilet; ...). Every start reaches an answer for every task
its scene has; none starts within reach (< 0.5 m).

| scene | rest | wash | cold | meal | toilet | cook | work | warm |
|---|---|---|---|---|---|---|---|---|
| 00813 | bed ×2, sofa ×2 | sink ×2 | refrigerator | – | toilet | stove, microwave | desk | – |
| 00827 | bed ×2, couch ×2, armchair | sink ×2 | refrigerator | – | toilet ×2 | stove | desk | fireplace |
| 00848 | bed ×2, bench, armchair ×2 | sink ×4 | refrigerator | – | toilet ×2 | microwave, cooker | – | fireplace |
| 00853 | bed ×2, sofa ×2, armchair ×2, l-shaped sofa | sink ×4 | refrigerator | dining table | toilet ×2 | microwave, oven and stove | computer desk | fireplace |
| 00871 | bed ×2, couch ×3, sofa chair ×3, rocking chair | sink ×6 | refrigerator ×2 | – | toilet | oven, microwave, stovetop | desk | – |
| 00876 | couch, armchair ×5, circular sofa ×3, sofa seat ×2 | sink ×6 | refrigerator | – | toilet | microwave, oven and stove | – | – |
| 00880 | couch, bench ×2 | sink | refrigerator | – | toilet ×2 | microwave, oven and stove | desk | – |

44 tasks; × 3 starts × 3 variants (paper, ours, ours + words) = 396 episodes (`hpc/part2_scenes.sbatch`, one job per
scene). Words: the same Step 4 file (the LLM saw only the phrase). Meal is testable in one scene only (most scenes
label no dining table); warm in three.

---
## Step 0 (done late, at the user's request): reproduce the paper's own numbers (24 Nov 2026)

**Why:** a port is only a fair test bed if it reproduces what the paper measured. Every new idea is built on top of it.

**How** (`scripts/reproduce_atlas.py`, job 16701, 65 min on one 24 GB MIG slice):

- HM3D 00824, the scene of the paper's Table 6
- the paper's PCA (`ipca_coco_indoor_24.pt`), every frame mapped, local-map radius 5 m (upstream defaults)
- a fixed coverage path: 14 farthest-point waypoints, a 360° turn at each, 1,063 frames
- the same path mapped with 2 m submaps, 5 m submaps and none

Full table, sources and reasons: `docs/limitations_and_extensions.md`, "Reproduction". Plots:
`outputs/plots/repro_table6.png`, `outputs/plots/repro_fig15.png`.

| result | paper | ours | verdict |
|---|---|---|---|
| Table 6 peak GPU, 2 m / 5 m / none | 9.68 / 12.51 / 16.32 GB | 6.95 / 7.69 / 10.73 GB | ordering and ratio (1.54× vs 1.69×) reproduced |
| render PSNR / SSIM / depth RMSE | 20.69 / 0.80 / 0.33 m (outdoor) | 22.8 / 0.79 / 0.12 m | reproduced |
| Fig. 15 collision check | linear, > 1 s at 10⁷ | log-log slope 1.03 from 10⁶ up (1.19 over 10⁵–2×10⁷), 1.3 s at 10⁷ | reproduced |
| 3D segmentation mIoU | 0.15 (ScanNet, 20 classes) | 0.021 (68 HM3D classes) | not comparable (ScanNet licence) |
| time per frame | 0.21 s | 0.56 s | slower (quarter GPU) |

**New findings:**

1. **The r* cut-off does not speed up a GPU collision check.** Selecting the Gaussians within r* touches all of them, so it costs as much as checking them all.
2. **Submaps cut peak memory by 35% here**, but this house fits the robot's 20 GB card even without them.
3. **The 24-number features confuse close words:** in the final Fig. 12 run (job 17007) only bed and dining table retrieve the right region; sofa retrieves the bedroom, and refrigerator, toilet and fireplace unrelated regions (A67, A70).

Fig. 12 rendered empty on the first two runs (offloaded submap, A67; no region nodes without submaps, A70); job 17007 produced 6 usable renders that match the real views (`outputs/repro/fig12_render_vs_real.jpg`).

## New direction: drop LLM words a robot-sized model scores as a poor fit (24 Nov 2026; method frozen before the run)

**Why:** in Step 4, 6 of 13 wrong stops were a correct check of a wrong word (couch for "warm up", chair for "work on
a laptop", microwave for "family meal"; A64). The robot's GPU has ~4 GB to spare, so whatever fixes this must run on
the CPU or be small.

**Offline check** (`scripts/task_fit.py`, CPU job 16707): four LLMs scored "would a <word> be a good answer to
<task>?" on 704 labelled pairs (`outputs/part2/taskfit/report.md`).

| model | AUC | replay: wrong stops removed / successes lost |
|---|---|---|
| 7B | 0.98 | 1 / 0 |
| 3B | 0.76 | 9 / 7 |
| 1.5B | 0.93 | 6 / 0 |
| 0.5B | 0.70 | 4 / 0 |

Replay basis: 18 wrong stops in 00824 + 00813. The 1.5B needs ~3 GB of RAM and 2.4 s on the CPU, once per task, before driving.

**Frozen method** (`data/tasks/00824-Dd4bFSTQ8gi_decomposed_fit.json`, A68): `ours+llm+fit` uses the 7B words minus those the 1.5B scores below τ = 0.439. τ was chosen on 00824's labels only.

**Test:** the 6 houses 00827–00880, held out (job 16762). 00824 and 00813 are reported apart (job 16763), because the model was picked after seeing their replay. Report: `scripts/part2_fit_report.py`.

**Prediction written before the run:** fewer wrong stops for "work", "meal", "wash" and "toilet"; no change for "warm" (couch is kept). There is a risk of lost successes for "cook" where the microwave is the nearest answer.

## More scenes, result (option 1): 7 new single-floor HM3D houses (jobs 16673–16679)

396 episodes: 7 houses (00813 00827 00848 00853 00871 00876 00880) × the frozen tasks each house has × 3 starts ×
3 rules. Answer lists frozen and approved before any run. Report: `python scripts/part2_scenes_report.py` ->
`outputs/part2/scenes/report.md`, plots `outputs/plots/part2_scenes_*.png`.

| | paper's rule, phrase | ours, phrase | ours + LLM words |
|---|---|---|---|
| success (2 m) | 27/132 = 20% [14–28%] | 36/132 = 27% [20–35%] | **61/132 = 46% [38–55%]** |
| wrong stops / out of steps | 105 / 0 | 73 / 23 | 68 / 3 |
| SPL | 0.049 | 0.063 | 0.193 |
| LLaVA accuracy at stops | 0.25 | 0.29 | 0.54 |
| peak GPU memory | 15.9 GB | 16.5 GB | 17.0 GB (robot: 20 GB) |

Paired tests (same task and start; house bootstrap; exact McNemar):

- **ours + words vs ours**: +19 pts, houses [+11, +28], 28 won / 3 lost, p < 0.0001; positive in **all 7 houses**.
- **ours + words vs paper**: +26 pts [+17, +38], 35 won / 1 lost, p < 0.0001; positive in all 7 houses.
- **ours vs paper on abstract phrases**: +7 pts [−2, +16], 20 / 11, p = 0.15: not significant. Our check cuts wrong
  stops (105 -> 73) but many of those episodes then run out of steps (23): checking cannot help when CLIP is
  pointed at the wrong things by the phrase.

**Predictions (Step 4 write-up) vs outcome.** Words help beyond 00824: confirmed and larger than on 00824 (+19 vs +21
there, now significant). The 00824 result was not a one-house accident. The new main failure is the same as in Step
4: 68 wrong stops remain with words, many beside an LLM word that is not an answer (chair for "work", table for
"work", couch for "warm"), i.e. the L7 "right check, wrong word" case the fit test (jobs 16762/16763) targets.

**Caveats.** Words are from one prompt, one model (7B, made once offline on a cluster GPU, no LLM loaded during
runs) and are 12 of 32 correct under the written rule (`docs/limitations_and_extensions.md`). Single-floor houses
only (L9). Peak GPU 17.0 GB fits the 20 GB card but leaves ~3 GB, less than the earlier 14–16 GB estimate.

# Official HM3D ObjectNav v2 (val): paper's stop rule vs ours (25-28 Nov 2026)

Question: does the gain from our stop rule (Part 1) survive the official benchmark, scored by its own success rule?
Setup: 8 single-floor HM3D val houses (00813 00824 00827 00848 00853 00871 00876 00880) x 12 evenly spaced official
episodes x 2 stop rules; 500 steps; success = stop called with geodesic distance <= 0.1 m to a goal view point; SPL
with the episode's geodesic start distance. Stop check exactly as released (LLaVA-OneVision 0.5B 4-bit NF4,
`check_termination`, A76/A78). Two motion arms: Habitat's path follower (navmesh, as rounds 1-7) and ATLAS's own
chance-constrained planner on the robot's map (port, A76) with our frontier exploration added (ATLAS has none, A8).
Report: `python scripts/report_objectnav.py` -> `outputs/objectnav_report/`; plot `scripts/plot_objectnav.py`.

**Habitat path follower (final, jobs 17086-17283).**

| | paper's rule | ours |
|---|---|---|
| official success | 11/96 = 12% [6%, 19%] | **28/96 = 29% [21%, 39%]** |
| SPL | 0.035 | 0.166 |
| main failure | stopped at the wrong place 36 | stopped within 1 m but not 0.1 m: 30 |

Paired: ours - paper **+18 pts [+5, +32]**, 23 won / 6 lost, McNemar p = 0.0023, better in 5 houses, worse in none.

<!-- on:begin atlas (written by scripts/finalize_objectnav.py) -->
**ATLAS's planner (v3, after the exploration fixes A81, A83; final, 29 Nov).**

| | paper's rule | ours |
|---|---|---|
| official success | 5/96 = 5% [2%, 12%] | **19/96 = 20% [13%, 29%]** |
| SPL | 0.017 | 0.077 |
| episodes / houses | 96 / 8 | 96 / 8 |
| gave up (explored everything) | - | 40/96: 14 had seen the whole house, 26 had not (18 under 40% seen) |

Paired: ours - paper **+15 pts [+6, +23]**, 16 won / 2 lost, McNemar p = 0.0013, better in 6 houses, worse in 0.
ATLAS planner vs Habitat follower (same episodes): paper's rule -6 pts [-14, +0], p = 0.15; ours -9 pts [-17, +0], p = 0.15.
<!-- on:end atlas -->

**What this shows.** The ordering from Part 1 holds on the official benchmark with the official rule, with either
motion layer: ATLAS's own "one yes ends the task" check is the weak link. Absolute rates are low for both rules,
partly because the official 0.1 m rule fails stops that land within a metre of the object (30 of ours with the
follower), which Part 1's 2 m rule counted.

**Caveats.** 12 episodes per house, single-floor houses only (L9). With ATLAS's planner, our added exploration still
gives up early in about a quarter of our-rule runs with part of the house unseen (A84, L13), so that arm understates
what ATLAS plus a good explorer would do; both rules share the same explorer, so the comparison between rules is
paired and fair. GPU: 24 GB MIG slices; two episodes needed more than 24 GB (A80, A84).

## Plan item 2: our stop check inside VLFM (pre-registered 3 Dec 2026, before any run)

**Question.** Our check beat ATLAS's check inside two weak explorers (pooled +14 pts, p = 1.1e-5). Does it still help
a stronger navigator? VLFM (ported) gets 45/96 = 47% on the same 96 official HM3D ObjectNav v2 val episodes.

**Arms (same 96 episodes, paired).** `vlfm` = existing run (jobs 18736-39 + 19345, `outputs/vlfm/`), unchanged.
`vlfm+ours` = `scripts/run_vlfm.py --check ours` (`outputs/vlfm_ours/`): before VLFM may stop at its target,
LLaVA-OneVision 0.5B (4-bit, as ObjectNav) is asked "Is there a <word> in this image?" about a crop covering ~3 m of
scene around VLFM's own detection mask, from <= 3 m. First look < 0.3 or mean of 2 looks <= 0.5 -> spot rejected
(deleted from VLFM's object map, ignored within 1 m); else confirmed and VLFM drives on and stops as usual. If VLFM
stops with its target not in view within 3 m, its stop stands (logged as unverified).
Deviations from our ObjectNav rule, forced by VLFM: candidate = VLFM's detection, not a CLIP-map region; 2nd look =
next frame with the target in view (VLFM keeps moving), not a 10-degree turn; crop scaled to 640x480.

**Metric and test.** Official success (STOP within 0.1 m of a goal view point, 500 steps) and SPL; paired McNemar on
the 96 episodes, 95% cluster-bootstrap CI over houses; decisions analysed with the logged ground-truth distance.

**Predictions (written before running).**
1. Ceiling: VLFM's 51 failures are 24 stops 0.1-1 m short (right object, success radius), 11 at the wrong place and
   16 out of steps. A stop check can only fix the 11, so the gain is at most +11 pts.
2. Expected: wrong-place stops 11 -> <= 6; real finds wrongly rejected <= 4; out-of-steps rises (rejections cost
   steps). Net change in [-4, +7] pts; not significant at 96 episodes is the most likely outcome.
3. Claim rule: "our check transfers to VLFM" only if McNemar p < 0.05 with more wins than losses. Otherwise we report
   it as not shown, with the decision analysis (which rejections hit real vs wrong objects).

**Item 2 smoke tests (00824, 2 episodes each).** 19932: VLFM's venv has transformers 4.26 (no LLaVA-OneVision) ->
LLaVA moved to a worker process on the atlas env (`scripts/llava_worker.py`). 19940: the worker was started with
`sys._base_executable`, which still points into the venv -> use the interpreter's real path. 19944: worker up (4-bit
nf4); our check crashed (KeyError 'robot_xy') because VLFM empties its observation cache at the end of each step ->
keep the position when VLFM caches it. 20021: both episodes ran, outcomes identical to plain VLFM (chair: wrong-place stop 4.06 m from goal, LLaVA said yes 0.93 and 0.95 at 1.6 and 1.3 m; sofa: never stopped). Gap found: at its stop VLFM is ~0.9 m away and the target was out of view, so the check passed without deciding. **Amendment (4 Dec, before the full run):** at a stop with the target out of view, decide on the looks already taken of the same candidate (within 1 m); only a candidate never seen within 3 m keeps VLFM's stop unchecked. Ceiling, prediction and claim rule unchanged.

**Item 2 result (jobs 20091-92, 4 Dec).** VLFM + our check 46/96 (48%) vs VLFM 45/96 (47%) on the same episodes:
+1 pt [+0, +3], won 1 / lost 0, McNemar p = 1.0. Inside the predicted range (-4 to +7); below the claim rule, so **no
claim**: our check does not improve VLFM. Why: LLaVA said yes on 153 of 154 looks. Of VLFM's 11 wrong-place stops, it
rejected 1 (that episode then succeeded), confirmed 6 with P(yes) >= 0.90, and could not check 4 (target out of view,
or nothing in VLFM's map). The confirmed ones are real objects of the asked category that are not the episode's goal
instances, which a yes/no presence question cannot separate. It never rejected a real find (A103).

## Plan item 3: LLM words on a blind answer key (pre-registered 3 Dec 2026, before any labelling)

**Problem.** "LLM words help abstract tasks" (+19 pts, 7 houses) is set aside because we wrote both the method and the
answer key (`scripts/propose_answers.py`). **Fix, in order:**
1. Two team members who have not seen our key or results label all 325 object categories of the 8 houses for the 8
   frozen tasks (`labelling/`, instructions and fixed rules in `labelling/README.md`). No GPU.
2. Re-score all 528 logged episodes (7 houses x 4 variants) with their key: `scripts/rescore_abstract.py`. The
   re-scorer reproduces all 528 logged outcomes with our old key (`--check-old`, 3 Dec). Claim key = both said Y;
   sensitivity = either said Y; agreement = Cohen's kappa per task.
3. Only if the gain survives step 2: three paraphrased decomposition prompts (written and frozen before running) and a
   repeat run, on the 7 held-out houses (~9 GPU-h, asked separately).

**Claim rule.** "LLM words help" only if ours+llm vs ours stays positive with McNemar p < 0.05 under the both-Y key.
**Prediction.** Labellers will reject some of our ACCEPT entries (e.g. "bench" for rest, "microwave" for cook) and add
some we excluded (e.g. "radiator" for warm); the gain shrinks but stays positive (we expect +10 to +20 pts).
