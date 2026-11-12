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
sequence = 2 starts × (reuse + scratch) (job 12876, `outputs/round4/sequence/`). Results: below.
