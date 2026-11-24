# Demo videos, Rounds 1–7

Every video the talk deck uses, renamed by round, house, target and outcome. Each `.mp4` has a `.md` with the task, the stop rule, the result, timestamps to watch and how to read the screen. Videos are recorded at 12 frames/s, one frame per agent step (step ÷ 12 = seconds). Round 4's runs had no usable video (200-step smoke tests), so Round 4 is explained with a figure on slide 7.

| # | Round | House | Find | Rule | Outcome | Length |
|---|---|---|---|---|---|---|
| 01 | R1 | apartment | TV | paper loop | "found" by luck, 4–5 m away | 38 s |
| 02 | R2 | apartment | TV | 2 yes in a row | never stops (extra) | 40 s |
| 03 | R3 | apartment | TV | walk up + check twice | stops at the sofa, unscorable | 5 s |
| 04 | R5 | apartment | TV | paper's | false stop, 3.5 m (TV in view, too far) | 22 s |
| 05 | R5 | apartment | TV | ours | success, 1.6 m | 9 s |
| 06 | R6 | MP3D house | toilet | paper's | false stop at step 37, toilet not in view | 5 s |
| 07 | R6 | MP3D house | toilet | ours | success, 1.5 m | 21 s |
| 08 | R7 | ReplicaCAD A | sofa | paper's | false stop, 3.6 m, sofa not in view | 26 s |
| 09 | R7 | ReplicaCAD A | sofa | ours | success, 1.0 m | 27 s |

## Which to show if time is short

**Show these three (about 45 s of video in total):**

1. **01, Round 1 at 2× (~19 s), on slide 4.** It's the only video that shows the whole loop from the start: the 360° turn, exploring with stars, the heatmap, LLaVA's answer and the stop. Once the audience has seen it, every later video makes sense. It also shows the problem the project is about: one shaky "yes" ends it.
2. **06 + 07, Round 6 toilet, on slide 10.** Play 06 in full (5 s): the paper's rule stops after the opening turn with no toilet in view. Then let 07 run, or jump to ~17 s, to show ours keep searching and confirm the real toilet. This is the paper's failure mode at its clearest, in a house we never tuned on.
3. **08 + 09, Round 7 sofa, on slide 11, side by side at 1.5× (~18 s).** Same start, opposite outcomes, in a house with exact labels: the strongest single piece of evidence for the result slide that follows.

**Optional, if you have 10 more seconds:** 03 (Round 3, 5 s). It introduces the magenta ★ walk-up-and-check and shows why we needed labels.

**Skip, or show as a still:**

- **04 + 05 (Round 5 TV).** Ours is clearly better (83 vs 245 steps), but the paper's "false stop" had the TV in view and failed only on distance. An interviewer who looks closely could call that a scoring technicality. Use the slide's poster frames and the 25% vs 83% table instead.
- **02 (Round 2).** 40 s of searching with no stop; the lampshade still on slide 5 makes the point faster.

**In the deck:** slides 6 and 8 still show their poster frames if you don't press V, so skipping a video doesn't leave a black box.

These files are copies; the originals stay in `outputs/`. The `.mp4` files are git-ignored (about 60 MB), so copy this folder along with `talk/` when moving the presentation.

## Part 2 videos (abstract tasks, HM3D)

Made by `scripts/part2_demo.py` from the episode logs (timestamps in each `.md`).

| # | Part | House | Find | Rule | Outcome | Length |
|---|---|---|---|---|---|---|
| 10 | P2 | 00824 | place to rest | ours | Out of steps (400), ended 2.57 m from the nearest answer | 33 s |
| 11 | P2 | 00824 | place to rest | ours + words | Success, 1.35 m from the nearest answer (couch) | 4 s |
| 12 | P2 | 00824 | place to cook dinner | paper | Wrong stop, 2.26 m from the nearest answer (VLM yes (paper rule)) | 4 s |
| 13 | P2 | 00824 | place to cook dinner | ours + words | Success, 1.63 m from the nearest answer (stove) | 6 s |
| 14 | P2 | 00824 | place to warm up on a cold evening | ours + words | Wrong stop, 7.55 m from the nearest answer (VLM confirmed (mean P(yes) 0.93)) | 4 s |
