# 07_R6_MP3D-house_find-TOILET_OUR-rule_success

- **Task:** Find the **toilet**, same start as 06
- **Stop rule:** Our stop rule
- **Result:** **Success**, 1.5 m from the toilet, 233 steps, 6.5 m
- **Length:** 21 s at 1× (deck plays it at 1.5×)
- **Shown on:** deck slide 10
- **Source:** `outputs/round6/mp3d/17DRP5sb8fy_toilet_s0_ours.mp4`

## What to watch

- 0–18 s: explores; no false stops
- ≈18.3 s (step 220): candidate found (0.3 m from the real toilet)
- ≈18.5 s (steps 221–222): crop P(yes) 0.87, 0.71 → confirmed, drives up

## Why it's here

Pair with 06. Note the 6 s → 18 s difference: ours spends longer searching, which is why SPL is equal in this house.

**Screen:** top left = camera; top right = CLIP heatmap (how much each pixel matches the word, blue → red); bottom = top-down map (grey = walkable floor, dots = 3D map coloured by relevance, blue line = path, red arrow = agent, yellow ★ = exploring, green ★ = relevant goal). From Round 4 on: a 3rd panel = what LLaVA's answer rests on, a magenta box on that 3rd panel = the crop LLaVA was asked about (our rule only), magenta ★ = candidate being checked, red × = rejected, cyan ◆ = real object (from labels, display only). From Round 5 on, a graph strip at the bottom: white = distance to the real target, cyan = CLIP's top score, green bands = target in view, magenta dots = LLaVA P(yes).
