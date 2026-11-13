# 04_R5_apartment_find-TV_PAPER-rule_stops-3.5m-away

- **Task:** Find the **TV** in the labelled apartment, start 0
- **Stop rule:** Paper's stop rule: relevant pixel within 2.5 m → LLaVA on the whole image → first "yes" stops
- **Result:** **False stop**: stopped **3.5 m** from the TV (success needs ≤ 2 m). 245 steps, 16.8 m. *Honest note:* the TV **was** in view when LLaVA said yes; it fails because it stopped too far away, not because it picked a wrong object
- **Length:** 22 s at 1× (deck plays it at 2×)
- **Shown on:** deck slide 8
- **Source:** `outputs/round5/apartment/apartment_1_tv_s0_paper.mp4`

## What to watch

- ≈3 s, 5.7 s, 14–18 s: five LLaVA questions, all "no" (P(yes) 0.12–0.35)
- ≈20 s (step 244): P(yes) 0.97 → stops where it stands, 3.5 m from the TV

## Why it's here

Pair with 05: same start, same task.

**Screen:** top left = camera; top right = CLIP heatmap (how much each pixel matches the word, blue → red); bottom = top-down map (grey = walkable floor, dots = 3D map coloured by relevance, blue line = path, red arrow = agent, yellow ★ = exploring, green ★ = relevant goal). From Round 4 on: a 3rd panel = what LLaVA's answer rests on, a magenta box on that 3rd panel = the crop LLaVA was asked about (our rule only), magenta ★ = candidate being checked, red × = rejected, cyan ◆ = real object (from labels, display only). From Round 5 on, a graph strip at the bottom: white = distance to the real target, cyan = CLIP's top score, green bands = target in view, magenta dots = LLaVA P(yes).
