# 11_P2_00824_rest_OURS+WORDS_success-1.35m

- **Task:** find **place to rest** (HM3D 00824, start 0)
- **Given to CLIP / LLaVA:** the LLM's words **bed, couch, chair, ottoman**
- **Stop rule:** Our Part 1 rule: contrastive CLIP → walk to candidate → LLaVA on a ~3 m crop from 2.5 m, 2 looks → final approach
- **Result:** **Success**, 1.35 m from the nearest answer (couch), 43 steps, path 0.5 m
- **Length:** 4 s at 1×
- **Source:** `outputs/part2/step4/00824-Dd4bFSTQ8gi_rest_s0_ours+llm.mp4`

## What to watch

- ≈0.0 s (step 0): an answer first in view
- ≈3.0 s (step 36): candidate picked, 0.0 m from the nearest answer → confirmed, mean P(yes) 0.79
- ≈3.0 s (step 36): LLaVA P(yes) = 0.782 (crop), an answer inside
- ≈3.1 s (step 37): LLaVA P(yes) = 0.796 (crop), an answer inside
- ≈3.5 s (step 42): end (VLM confirmed (mean P(yes) 0.79))

## Why it's here

Step 4: same start, the LLM's words (bed, couch, chair, ottoman) with synonym-aware confusers: the couch lights up, LLaVA confirms it, success.

**Screen:** top left = camera; top middle = CLIP heatmap (blue → red = how well each pixel matches the task words); top right = what LLaVA's answer rests on (occlusion evidence; magenta box = the crop it was asked about); middle = top-down map (grey = floor, dots = 3D map coloured by relevance, blue line = path, red arrow = robot, yellow ★ explore, green ★ relevant goal, magenta ★ candidate being checked, red × rejected, cyan ◆ real answers, display only); bottom graph: white = distance to the nearest answer, cyan = CLIP's top score, green bands = an answer is in view, magenta dots = LLaVA P(yes).
