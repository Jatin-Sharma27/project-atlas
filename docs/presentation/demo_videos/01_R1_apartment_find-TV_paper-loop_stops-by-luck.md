# 01_R1_apartment_find-TV_paper-loop_stops-by-luck

- **Task:** Find the **TV** in a scanned apartment (Habitat test scene `apartment_1`)
- **Stop rule:** Round 1: the paper's loop, ported. One LLaVA "yes" ends the run
- **Result:** "Task complete" at step 436, 14.5 m walked. Judged by eye (no labels yet): **luck**, stopped 4–5 m from the TV
- **Length:** 38 s at 1× (deck plays it at 2×)
- **Shown on:** deck slide 4
- **Source:** `outputs/round1/apartment_1_tv_s0.mp4`

## What to watch

- 0–3 s: turns 360° to seed the map
- ≈15–33 s: turns in place for ~216 steps. It had run out of goals (first misread as a scan hole, A32/A34)
- ≈36 s: LLaVA said "no" at step 432, then "yes" at step 436 → stop; the TV is only at the right edge of the frame and the heatmap is brightest on the sofa

## Why it's here

Shows the whole loop (explore → map → heatmap → ask LLaVA → stop) and the core problem: a single unreliable "yes" decides the run.

**Screen:** top left = camera; top right = CLIP heatmap (how much each pixel matches the word, blue → red); bottom = top-down map (grey = walkable floor, dots = 3D map coloured by relevance, blue line = path, red arrow = agent, yellow ★ = exploring, green ★ = relevant goal).
