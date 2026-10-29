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

## Round 2: robustness fixes (in progress)

- **Changes:** stuck detection (no progress for 20 steps → drop goal); stop needs 2 consecutive VLM "yes";
  every VLM query logged with the image it saw; per-step collision flag + wall-crossing check logged.
- **Reference test:** apartment_1, "tv", seed 0 → `outputs/round2/`.
