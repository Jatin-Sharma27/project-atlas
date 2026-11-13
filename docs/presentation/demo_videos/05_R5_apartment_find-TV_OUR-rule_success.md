# 05_R5_apartment_find-TV_OUR-rule_success

- **Task:** Find the **TV**, same start as 04
- **Stop rule:** Our stop rule: contrastive CLIP → walk to candidate → LLaVA on a ~3 m crop from 2.5 m, 2 looks → final approach
- **Result:** **Success**, 1.6 m from the TV, **83 steps**, 4.3 m (paper's rule: 245 steps, 16.8 m)
- **Length:** 9 s at 1×
- **Shown on:** deck slide 8
- **Source:** `outputs/round5/apartment/apartment_1_tv_s0_ours.mp4`

## What to watch

- ≈5.3 s (step 64): candidate found (0.13 m from the real TV)
- ≈6 s (steps 72–73): two looks on the crop, P(yes) 0.68 and 0.76 → confirmed
- then drives up and stops

## Why it's here

Pair with 04: ours finishes 3× faster and closer.

**Screen:** top left = camera; top right = CLIP heatmap (how much each pixel matches the word, blue → red); bottom = top-down map (grey = walkable floor, dots = 3D map coloured by relevance, blue line = path, red arrow = agent, yellow ★ = exploring, green ★ = relevant goal). From Round 4 on: a 3rd panel = what LLaVA's answer rests on, a magenta box on that 3rd panel = the crop LLaVA was asked about (our rule only), magenta ★ = candidate being checked, red × = rejected, cyan ◆ = real object (from labels, display only). From Round 5 on, a graph strip at the bottom: white = distance to the real target, cyan = CLIP's top score, green bands = target in view, magenta dots = LLaVA P(yes).
