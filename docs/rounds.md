# Test rounds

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
