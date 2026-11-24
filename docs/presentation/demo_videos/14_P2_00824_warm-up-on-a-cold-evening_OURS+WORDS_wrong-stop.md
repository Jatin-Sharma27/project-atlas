# 14_P2_00824_warm-up-on-a-cold-evening_OURS+WORDS_wrong-stop

- **Task:** find **place to warm up on a cold evening** (HM3D 00824, start 0)
- **Given to CLIP / LLaVA:** the LLM's words **couch, radiator, blanket, fireplace**
- **Stop rule:** Our Part 1 rule: contrastive CLIP → walk to candidate → LLaVA on a ~3 m crop from 2.5 m, 2 looks → final approach
- **Result:** **Wrong stop**, 7.55 m from the nearest answer (VLM confirmed (mean P(yes) 0.93)), 43 steps, path 0.5 m
- **Length:** 4 s at 1×
- **Source:** `outputs/part2/step4/00824-Dd4bFSTQ8gi_warm_s0_ours+llm.mp4`

## What to watch

- ≈3.0 s (step 36): candidate picked, 7.46 m from the nearest answer → confirmed, mean P(yes) 0.93
- ≈3.0 s (step 36): LLaVA P(yes) = 0.928 (crop), no answer inside
- ≈3.1 s (step 37): LLaVA P(yes) = 0.93 (crop), no answer inside
- ≈3.5 s (step 42): end (VLM confirmed (mean P(yes) 0.93))

## Why it's here

The decomposition's own failure (A64): the LLM listed 'couch' for 'warm up on a cold evening'. CLIP finds a couch, LLaVA is right that it IS a couch (P(yes) 0.93), and the robot stops there. The check is right; the word is wrong.

**Screen:** top left = camera; top middle = CLIP heatmap (blue → red = how well each pixel matches the task words); top right = what LLaVA's answer rests on (occlusion evidence; magenta box = the crop it was asked about); middle = top-down map (grey = floor, dots = 3D map coloured by relevance, blue line = path, red arrow = robot, yellow ★ explore, green ★ relevant goal, magenta ★ candidate being checked, red × rejected, cyan ◆ real answers, display only); bottom graph: white = distance to the nearest answer, cyan = CLIP's top score, green bands = an answer is in view, magenta dots = LLaVA P(yes).
