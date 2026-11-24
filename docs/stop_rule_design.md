# Check before stopping: the design logic of our stop rule

ATLAS ends a task the first time LLaVA answers "yes". This document explains why that is not enough, what our rule does
instead, the reason behind every step (each tied to a measurement in `docs/rounds.md` or a log entry in
`docs/engineering_log.md`), how it relates to published work, and why it fits the paper's robot hardware.

## 1. The paper's rule and why it fails

**ATLAS (Sec. III.C, "Task termination criteria"):** every second mapping update, take the current camera frame, mask
pixels beyond the depth range, and if any pixel's CLIP relevancy to the task is above a threshold, ask LLaVA-OneVision
0.5B *"Is there a <task> in this image?"* about the **whole image**. One "yes" ends the task.

The paper never measures whether that stop is right: each robot task ran once (p. 14). In simulation with ground truth,
we measured three ways it goes wrong:

| failure | what happens | evidence |
|---|---|---|
| **CLIP false alarm** | a look-alike (lampshade for a TV, armchair for a sofa) lights up the heatmap and triggers a question | Round 2 lampshade; A47 |
| **LLaVA says yes to the room, not the object** | asked about a whole image, LLaVA answers yes when the target *could* be there; ~55% of wrong candidates still get "yes" | Round 6 replay (AUC 0.75, 0.5B; 0.76, 7B) |
| **stop from too far** | the robot says "found" with the object on screen 2–6 m away, and never drives to it | Part 2 Step 1: 8 of the paper's 15 failures |

Result: the paper's rule succeeds 11–50% of the time in unseen houses, and its false stops are 50–89% (Part 1 summary).

## 2. Our rule as a decision procedure

```mermaid
stateDiagram-v2
    [*] --> Search
    Search --> Approach: enough task-relevant pixels (CLIP vs look-alikes > 0.6 on >= 0.3% of the frame), not near a rejected spot
    Approach --> Face: within 2.5 m along the line of sight it was seen from
    Approach --> Search: approach timed out / unreachable (rejected)
    Face --> Verify: candidate within +-15 deg of the camera centre
    Verify --> Search: look 1 P(yes) < 0.3 (rejected)
    Verify --> Verify: look 2 after a 10 deg turn
    Verify --> Final: mean P(yes) of 2 looks > 0.5
    Verify --> Search: mean P(yes) <= 0.5 (rejected)
    Final --> [*]: within 1.2 m of the candidate -> report "found"
    Search --> Approach: no goals left -> re-check the most relevant spot in the whole map
```

In words: **find a candidate in 3D → go to a fixed checking distance → look at the candidate, not the room → look twice
→ only then drive up and report.**

## 3. Why each step (principle → measurement)

| # | step | why | measured in |
|---|---|---|---|
| 1 | **Separate "where" from "whether"**: CLIP's map proposes a 3D candidate (median of relevant pixels); LLaVA decides | CLIP is good at *where* something might be, bad at *whether* it is the thing; LLaVA the reverse. Asking LLaVA only about a localized candidate makes each question specific | Round 4 (A47) |
| 2 | **Score against look-alikes** (contrastive CLIP): a pixel counts for "TV" only if it beats "monitor", "picture", "sofa", ... | Plain CLIP scores the task only against "background", so anything vaguely similar wins. Cuts false candidates before any VLM call | Round 4; Round 5 ablation |
| 2b | **…but the look-alike list must depend on the task** | A fixed list contained the answers of abstract tasks ("place to rest": bed, sofa) and blinded the agent (CLIP 0.013 on the answers) | Part 2 Step 3, A63; fixed in Step 4 |
| 3 | **Ask about a crop of ~3 m of scene around the candidate**, not the whole image | 3 m measured best: real TV P(yes) >= 0.81, lampshade/painting/plant <= 0.23. A 1.2 m crop showed a TV as a black rectangle (0.27) | `scripts/diag_crop_context.py`, A47 |
| 4 | **From a fixed distance (2.5 m), facing the candidate** | The crop then covers the same amount of scene every time, so one threshold works. Stepping closer for the 2nd look rejected a real TV (0.74 → 0.20 at 1.75 m) | A47, Round 5 |
| 5 | **Two looks, decide on the mean; reject early if look 1 < 0.3** | One view can be ambiguous (occlusion, odd angle); two views 10 degrees apart average out single-view noise. Clear "no" on look 1 saves time | Round 5 |
| 6 | **Then drive up to 1.2 m and report** | Stopping at the checking distance (2.5 m) was scored as a false stop under the 2 m success rule even when right | A48 |
| 7 | **Remember rejected spots (1 m)** | Prevents re-checking the same wrong object forever | Round 4 |
| 8 | **When nothing is left to explore, re-check the most relevant place in the whole map** (incl. offloaded submaps) | With map reuse, a target seen earlier sat in an offloaded submap and was invisible | A47 |

**Thresholds** (0.6 relevancy, 0.3% of pixels, 2.5 m, 0.3 / 0.5 P(yes), 1.2 m) were set in Rounds 4–5 on the
design apartment and then **never changed** for the unseen houses, MP3D, ReplicaCAD and all of HM3D (Part 2).

## 4. Evidence that it works

| test | paper's rule | ours | paired difference |
|---|---|---|---|
| 3 unseen houses, Part 1 (MP3D, ReplicaCAD ×2) | 11–50% | 56–89% | **+35 pts [+18, +51], p = 0.0002** |
| HM3D 00824 (paper's scene), concrete objects | 17% | 61% | **+44 pts [+22, +67], p = 0.008** |
| HM3D 00824, abstract tasks + LLM words | 17% | 38% | +21 pts [0, +42], p = 0.13 (24 pairs) |
| 7 new HM3D houses, abstract tasks | *running* | *running* | – |

The step-by-step ablations (contrastive only, crop only) are in Round 5: both parts matter.

## 5. Related work: what is the same, what is ours

Checking a candidate before stopping is an established idea in zero-shot object navigation; we do not claim it as new.

| work | how it verifies | relation to ours |
|---|---|---|
| [STRIVE](https://arxiv.org/abs/2505.06729) (CoRL 2025) | VLM-based target verification inside a room/viewpoint graph policy | same principle (step 1) |
| [ZONDA](https://arxiv.org/pdf/2607.21025) | keeps several views of each candidate, scores view quality, VLM reasons over context and close-up to reject look-alikes (radio vs TV) | closest: multi-view + context (our steps 3–5) |
| [PIGEON](https://arxiv.org/html/2511.13207v1) | verification triggered by detector confidence; VLM gets multi-view snapshots | same trigger-then-verify structure |
| [SR-Nav](https://arxiv.org/pdf/2603.18443) | VLM check of suspected false positives with crop + context + relations | crop-with-context (our step 3) |
| [FSUNav](https://arxiv.org/pdf/2604.03139) | global scene check + local instance matching | two-level check |
| [Unlu et al. 2024](https://arxiv.org/html/2410.21926v1) | detector + separate validating VLM | detector/validator split (our step 1) |
| [ConsistNav](https://arxiv.org/pdf/2605.09869) | suppresses unverified stopping | targets the same failure |

**What is specific to this project:** (a) it is built into ATLAS's language-embedded Gaussian-splat map and its
existing LLaVA checker, without new models; (b) the crop size, checking distance and thresholds are *measured* for the
paper's 0.5B checker, not assumed; (c) the effect is measured paired against the paper's own rule with ground truth,
which the paper could not do; (d) the finding that a fixed look-alike list breaks abstract tasks (A63) and the
task-aware fix.

## 6. Fit to the paper's hardware

The robot carries an **RTX 4000 Ada SFF (20 GB), Ryzen 5 3600, 32 GB RAM** and maps at **1 Hz** (paper Sec. IV.C,
Table 2). Our rule adds no model: it reuses the paper's CLIP-DINOiser and LLaVA-OneVision 0.5B.

| cost | paper's rule | ours | source |
|---|---|---|---|
| LLaVA questions per episode (HM3D, concrete / abstract / words) | 2.3 / 1.0 / 3.8 | 1.9 / 1.3 / 2.0 | episode logs |
| peak GPU memory of the whole stack (mapping + CLIP + LLaVA + display heatmaps) | 13.8–16.4 GB | 14.4–16.2 GB | episode logs |
| extra driving | none (stops early) | walk to 2.5 m + final 1.2 m approach | Part 1 competitive ratio 0.44–0.91 |

Both rules fit the 20 GB card with 4+ GB to spare; the display-only LLaVA heatmaps (`llava_maps`) are not needed on a
robot and would lower the peak further. Our rule asks LLaVA about as often as the paper's, and on a crop (fewer image
tokens).

## 7. Known limits

- Look-alikes LLaVA itself confuses still pass two looks (white armchairs → "sofa", desk monitor → "TV"): ~55% of wrong
  candidates get "yes" from both the 0.5B and 7B model (Round 6). A bigger checker does not fix it.
- The rule checks the *object words* it is given. With abstract tasks, a correct check of a wrong word (a couch for
  "warm up") still ends the task (A64).
- Walking up to check costs path: on successes, our path is less direct than the paper's few successes (competitive
  ratio 0.44–0.48 vs 0.67–0.75 in unseen houses), in exchange for far more successes.
