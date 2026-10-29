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

## Round 3: approach-and-verify (planned)

- When pixels look task-relevant, walk to that spot (3D position from depth), face it, then ask the VLM from close up
  (2 consecutive yes). A "no" marks that spot as rejected and search continues.
- When no goals are left, verify the most relevant remaining spot; if none, end as "not found" instead of spinning.
