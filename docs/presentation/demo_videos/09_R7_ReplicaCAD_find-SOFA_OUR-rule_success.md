# 09_R7_ReplicaCAD_find-SOFA_OUR-rule_success

- **Task:** Find the **sofa**, same start as 08
- **Stop rule:** Our stop rule
- **Result:** **Success**, 1.0 m from the sofa, 304 steps, 18.1 m
- **Length:** 27 s at 1× (deck plays it at 1.5×)
- **Shown on:** deck slide 11
- **Source:** `outputs/round7/apt_0/apt_0_sofa_s0_ours.mp4`

## What to watch

- 0–23 s: explores; does not stop at the lamp/table corner
- ≈23.3 s (step 280): candidate on the sofa (0.0 m from it)
- ≈24.5 s (steps 293–294): crop P(yes) 0.96 twice → confirmed, drives up

## Why it's here

Pair with 08: same start, opposite outcome.

**Screen:** top left = camera; top right = CLIP heatmap (how much each pixel matches the word, blue → red); bottom = top-down map (grey = walkable floor, dots = 3D map coloured by relevance, blue line = path, red arrow = agent, yellow ★ = exploring, green ★ = relevant goal). From Round 4 on: a 3rd panel = what LLaVA's answer rests on, a magenta box on that 3rd panel = the crop LLaVA was asked about (our rule only), magenta ★ = candidate being checked, red × = rejected, cyan ◆ = real object (from labels, display only). From Round 5 on, a graph strip at the bottom: white = distance to the real target, cyan = CLIP's top score, green bands = target in view, magenta dots = LLaVA P(yes).
