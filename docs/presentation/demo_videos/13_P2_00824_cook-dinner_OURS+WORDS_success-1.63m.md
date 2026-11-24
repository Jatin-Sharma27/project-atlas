# 13_P2_00824_cook-dinner_OURS+WORDS_success-1.63m

- **Task:** find **place to cook dinner** (HM3D 00824, start 0)
- **Given to CLIP / LLaVA:** the LLM's words **oven, stove, microwave, refrigerator**
- **Stop rule:** Our Part 1 rule: contrastive CLIP → walk to candidate → LLaVA on a ~3 m crop from 2.5 m, 2 looks → final approach
- **Result:** **Success**, 1.63 m from the nearest answer (stove), 70 steps, path 1.25 m
- **Length:** 6 s at 1×
- **Source:** `outputs/part2/step4/00824-Dd4bFSTQ8gi_cook_s0_ours+llm.mp4`

## What to watch

- ≈5.3 s (step 64): candidate picked, 0.27 m from the nearest answer → confirmed, mean P(yes) 0.76
- ≈5.5 s (step 66): LLaVA P(yes) = 0.796 (crop), no answer inside
- ≈5.6 s (step 67): LLaVA P(yes) = 0.719 (crop), no answer inside
- ≈5.8 s (step 69): end (VLM confirmed (mean P(yes) 0.76))

## Why it's here

Ours + words, same start: oven / stove / microwave scored by CLIP, candidate checked from 2.5 m, success.

**Screen:** top left = camera; top middle = CLIP heatmap (blue → red = how well each pixel matches the task words); top right = what LLaVA's answer rests on (occlusion evidence; magenta box = the crop it was asked about); middle = top-down map (grey = floor, dots = 3D map coloured by relevance, blue line = path, red arrow = robot, yellow ★ explore, green ★ relevant goal, magenta ★ candidate being checked, red × rejected, cyan ◆ real answers, display only); bottom graph: white = distance to the nearest answer, cyan = CLIP's top score, green bands = an answer is in view, magenta dots = LLaVA P(yes).
