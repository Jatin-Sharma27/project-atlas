# 08_R7_ReplicaCAD_find-SOFA_PAPER-rule_wrong-stop

- **Task:** Find the **sofa** in ReplicaCAD layout A (exact labels; never used for tuning), start 0
- **Stop rule:** Paper's stop rule
- **Result:** **False stop**, 3.6 m from the sofa, next to lamps and a table; sofa **not in view**. 285 steps, 15.3 m
- **Length:** 26 s at 1× (deck plays it at 1.5×)
- **Shown on:** deck slide 11
- **Source:** `outputs/round7/apt_0/apt_0_sofa_s0_paper.mp4`

## What to watch

- 0–23 s: explores the apartment
- ≈23.7 s (step 284): LLaVA P(yes) 0.99 on the whole image, no sofa in view → stops

## Why it's here

Final round, unseen house, exact labels: the paper's rule stops at the wrong place with high confidence.

**Screen:** top left = camera; top right = CLIP heatmap (how much each pixel matches the word, blue → red); bottom = top-down map (grey = walkable floor, dots = 3D map coloured by relevance, blue line = path, red arrow = agent, yellow ★ = exploring, green ★ = relevant goal). From Round 4 on: a 3rd panel = what LLaVA's answer rests on, a magenta box on that 3rd panel = the crop LLaVA was asked about (our rule only), magenta ★ = candidate being checked, red × = rejected, cyan ◆ = real object (from labels, display only). From Round 5 on, a graph strip at the bottom: white = distance to the real target, cyan = CLIP's top score, green bands = target in view, magenta dots = LLaVA P(yes).
