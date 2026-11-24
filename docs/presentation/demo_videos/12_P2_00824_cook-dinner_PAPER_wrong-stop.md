# 12_P2_00824_cook-dinner_PAPER_wrong-stop

- **Task:** find **place to cook dinner** (HM3D 00824, start 0)
- **Given to CLIP / LLaVA:** the phrase itself
- **Stop rule:** ATLAS's rule: stop on the first LLaVA 'yes' (whole image, CLIP-relevant pixels within 2.5 m)
- **Result:** **Wrong stop**, 2.26 m from the nearest answer (VLM yes (paper rule)), 53 steps, path 3.25 m
- **Length:** 4 s at 1×
- **Source:** `outputs/part2/step3/00824-Dd4bFSTQ8gi_cook_s0_paper.mp4`

## What to watch

- ≈4.3 s (step 52): LLaVA P(yes) = 0.829 (whole image), no answer inside
- ≈4.3 s (step 52): end (VLM yes (paper rule))

## Why it's here

The paper's rule given 'place to cook dinner': it stops on the first LLaVA yes, at the wrong place. Pair with 13.

**Screen:** top left = camera; top middle = CLIP heatmap (blue → red = how well each pixel matches the task words); top right = what LLaVA's answer rests on (occlusion evidence; magenta box = the crop it was asked about); middle = top-down map (grey = floor, dots = 3D map coloured by relevance, blue line = path, red arrow = robot, yellow ★ explore, green ★ relevant goal, magenta ★ candidate being checked, red × rejected, cyan ◆ real answers, display only); bottom graph: white = distance to the nearest answer, cyan = CLIP's top score, green bands = an answer is in view, magenta dots = LLaVA P(yes).
