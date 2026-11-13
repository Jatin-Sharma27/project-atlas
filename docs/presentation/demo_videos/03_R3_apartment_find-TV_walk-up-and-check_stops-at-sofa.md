# 03_R3_apartment_find-TV_walk-up-and-check_stops-at-sofa

- **Task:** Find the **TV**, same apartment and start
- **Stop rule:** Round 3: walk up to the candidate (magenta ★), face it, two-factor check (2 "yes" in a row from 2 viewpoints)
- **Result:** "Confirmed" after **39 steps**, but the candidate was the **sofa**; right or wrong was unknowable without labels
- **Length:** 5 s at 1×
- **Shown on:** deck slide 6
- **Source:** `outputs/round3/apartment_1_tv_s0.mp4`

## What to watch

- ≈3 s (step 36): candidate chosen, magenta ★ on the sofa
- ≈3.1–3.2 s (steps 37–38): LLaVA "yes" twice (whole image) → stop

## Why it's here

Short; introduces the magenta ★ walk-up-and-check and shows why ground truth was needed.

**Screen:** top left = camera; top right = CLIP heatmap (how much each pixel matches the word, blue → red); bottom = top-down map (grey = walkable floor, dots = 3D map coloured by relevance, blue line = path, red arrow = agent, yellow ★ = exploring, green ★ = relevant goal). New here: magenta ★ = candidate being checked, red × = rejected.
