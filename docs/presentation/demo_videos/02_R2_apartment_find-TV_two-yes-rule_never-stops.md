# 02_R2_apartment_find-TV_two-yes-rule_never-stops

- **Task:** Find the **TV**, same apartment and start as Round 1
- **Stop rule:** Round 2: stop needs two "yes" in a row; stuck detection; every LLaVA question logged
- **Result:** **Not found** in 450 steps (the limit), 14.0 m. LLaVA asked 3×, all "no" (correct)
- **Length:** 40 s at 1× (not played in the deck; the slide uses a still)
- **Shown on:** deck slide 5 (still image only)
- **Source:** `outputs/round2/apartment_1_tv_s0.mp4`

## What to watch

- ≈3 s (step 36): asked near the sofa → no
- ≈5.7 s (step 68): CLIP scores a **lampshade** 0.998 "tv"; LLaVA says no
- ≈35 s (step 420): asked at a painting → no; runs out of steps

## Why it's here

Extra, not in the deck. Shows CLIP's false alarms on dark rectangles, the reason for Round 4's contrastive CLIP.

**Screen:** top left = camera; top right = CLIP heatmap (how much each pixel matches the word, blue → red); bottom = top-down map (grey = walkable floor, dots = 3D map coloured by relevance, blue line = path, red arrow = agent, yellow ★ = exploring, green ★ = relevant goal).
