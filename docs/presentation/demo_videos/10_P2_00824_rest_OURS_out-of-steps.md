# 10_P2_00824_rest_OURS_out-of-steps

- **Task:** find **place to rest** (HM3D 00824, start 0)
- **Given to CLIP / LLaVA:** the phrase itself
- **Stop rule:** Our Part 1 rule: contrastive CLIP → walk to candidate → LLaVA on a ~3 m crop from 2.5 m, 2 looks → final approach
- **Result:** **Out of steps** (400), ended 2.57 m from the nearest answer, 400 steps, path 29.03 m
- **Length:** 33 s at 1×
- **Source:** `outputs/part2/step3/00824-Dd4bFSTQ8gi_rest_s0_ours.mp4`

## What to watch

- ≈0.0 s (step 0): an answer first in view
- ≈33.2 s (step 399): end (max steps)

## Why it's here

Step 3 / A63: our own Part 1 confuser list contains bed, sofa and chair, so for 'place to rest' the answers are scored as confusers and the map stays dark while couches are in view. Pair with 11.

**Screen:** top left = camera; top middle = CLIP heatmap (blue → red = how well each pixel matches the task words); top right = what LLaVA's answer rests on (occlusion evidence; magenta box = the crop it was asked about); middle = top-down map (grey = floor, dots = 3D map coloured by relevance, blue line = path, red arrow = robot, yellow ★ explore, green ★ relevant goal, magenta ★ candidate being checked, red × rejected, cyan ◆ real answers, display only); bottom graph: white = distance to the nearest answer, cyan = CLIP's top score, green bands = an answer is in view, magenta dots = LLaVA P(yes).
