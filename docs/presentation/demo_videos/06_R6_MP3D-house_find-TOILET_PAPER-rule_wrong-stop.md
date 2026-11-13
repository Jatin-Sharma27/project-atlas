# 06_R6_MP3D-house_find-TOILET_PAPER-rule_wrong-stop

- **Task:** Find the **toilet** in an unseen Matterport3D house (`17DRP5sb8fy`), start 0
- **Stop rule:** Paper's stop rule
- **Result:** **False stop** after **37 steps**, 3.4 m from the toilet, which was **not in view**
- **Length:** 5 s at 1×
- **Shown on:** deck slide 10
- **Source:** `outputs/round6/mp3d/17DRP5sb8fy_toilet_s0_paper.mp4`

## What to watch

- 0–3 s: the initial 360° turn
- ≈3 s (step 36): LLaVA "yes" with P(yes) 0.59 on an image with no toilet → stops immediately

## Why it's here

Clearest example of the paper's failure mode: one weak "yes" ends the search before it starts.

**Screen:** top left = camera; top right = CLIP heatmap (how much each pixel matches the word, blue → red); bottom = top-down map (grey = walkable floor, dots = 3D map coloured by relevance, blue line = path, red arrow = agent, yellow ★ = exploring, green ★ = relevant goal). From Round 4 on: a 3rd panel = what LLaVA's answer rests on, a magenta box on that 3rd panel = the crop LLaVA was asked about (our rule only), magenta ★ = candidate being checked, red × = rejected, cyan ◆ = real object (from labels, display only). From Round 5 on, a graph strip at the bottom: white = distance to the real target, cyan = CLIP's top score, green bands = target in view, magenta dots = LLaVA P(yes).
