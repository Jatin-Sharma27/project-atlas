# Published HM3D ObjectNav results: the reference point for our official-benchmark runs

**Status (2 Dec 2026).** These are **published numbers** from two papers, read directly from their tables. Our own results on the official HM3D ObjectNav v2 episodes are **final** (29 Nov; `outputs/objectnav_report/report.json`) and are in the last table below. The ported VLFM run on the same 96 episodes is **done** (jobs 18736-39 + 19345, 2 Dec): 45/96 = 46.9% [37.2, 56.8], SPL 0.193.

## Where each number comes from

| Source | What was read | Episodes | Success rule |
|---|---|---|---|
| VLFM, Yokoyama et al., ICRA 2024, [arXiv 2312.03275](https://arxiv.org/html/2312.03275), Table I | HTML full text | HM3D val: "2000 episodes across 20 scenes and 6 object categories"; the paper does not say v1 or v2 (CLOSER lists the same numbers under v1) | "stop is called within 1 m of any instance of the target object in 500 or fewer steps" |
| CLOSER, Wu et al., Oct 2026, [arXiv 2610.28476](https://arxiv.org/abs/2610.28476), Table III and Sec. IV-A/C | PDF pages 6–8 | HM3D v1 val 2,000 episodes; HM3D v2 val 1,000 episodes; 500-step budget | Standard ObjectNav; CLOSER rows are means of 3 seeds. Whether baseline rows were re-run or copied is not stated |

## HM3D ObjectNav v2 (val, 1,000 episodes): the version our runner uses

From CLOSER Table III (base systems, no CLOSER):

| Method | SR (%) | SPL (%) | Kind |
|---|---|---|---|
| ApexNav | 71.2 | 35.7 | open-vocabulary, zero-shot |
| L3MVN | 65.1 | 28.4 | trained on ObjectNav |
| **VLFM** | **63.6** | **32.5** | open-vocabulary, zero-shot |
| VoroNav | 54.9 | 30.2 | open-vocabulary |
| ESC | 51.6 | 26.4 | open-vocabulary |
| SemExp | 44.8 | 20.3 | trained on ObjectNav |
| DD-PPO | 33.5 | 15.6 | trained end-to-end |
| ZSON | 28.7 | 13.1 | open-vocabulary |
| VLFM + CLOSER (stop check added) | 66.1 | 34.1 | |

**The most relevant number for our story (CLOSER Sec. IV-C):** native VLFM on HM3D v2 fails 36.4% of episodes;
**19.4% are false stops** and 13.8% false rejects, so "the stopping decision accounts for over 90% of the failures".
Adding CLOSER's check cuts false stops to 6.4%. This is the same failure our Part 1 found in ATLAS (50–89% false
stops in unseen houses), measured independently on a different navigator.

## HM3D v1 (val, 2,000 episodes), for reference

| Method | VLFM Table I: SR / SPL | CLOSER Table III: SR / SPL |
|---|---|---|
| VLFM | 52.5 / 30.4 | 52.5 / 30.4 |
| ESC | 39.2 / 22.3 | 43.4 / 24.1 |
| ZSON | 25.5 / 12.6 | 25.5 / 12.6 |
| PIRLNav (trained) | 64.1 / 27.1 | – |

The two papers disagree on ESC (39.2 vs 43.4), so baseline numbers depend on who ran them. Quote the source with
every number.

## How our runs will differ from these (state this next to any comparison)

| | Published (above) | Our official-benchmark runs |
|---|---|---|
| Episodes | all 1,000 v2 val episodes, 36 scenes | 96 v2 val episodes in 8 single-floor scenes (12 per scene, evenly spaced through each scene's episode file; 224 were planned, cut to fit the GPU budget): a subset chosen for single floors, so not a random sample |
| Success | within 1 m of the target (official view points), ≤ 500 steps | same (official view points, 0.1 m), 500 steps |
| Camera | Habitat ObjectNav default | ATLAS's camera: 320×240, 90° field of view, 1.25 m high |
| Actions | 0.25 m forward, 30° turns | 0.25 m forward, 10° turns |
| Movement | the method's own planner | Habitat's navmesh follower (privileged, A31); a second arm uses ATLAS's own local planner on its own map, with frontier exploration (`atlas_sim/local_planner.py`) |
| Seeds | CLOSER: 3 seeds | 1 run per episode; runs are NOT deterministic across GPU nodes (A87: 4 of 8 test episodes changed outcome between two identical runs), so each paired result carries run-to-run noise (A90). Measured on an identical rerun of 2 houses (jobs 19333/34): 11 of 48 outcomes flipped (23%), both ways; the paired result held (8 / 0 -> 8 / 1). Headline pooled over 3 runs (A93) |

So our numbers will be a **reference point, not a ranking**: a different episode subset, camera and movement. A
fair head-to-head needs VLFM run on our exact 96 episodes, which is the port below.

## Our results on the same episodes

| Method | Episodes | SR (%) [95% Wilson] | SPL | False stops | Source |
|---|---|---|---|---|---|
| ATLAS's rule (paper), navmesh follower | 96 | 11.5 [6.5, 19.4] | 0.035 | 36 | `outputs/objectnav/` |
| Our stop rule, navmesh follower | 96 | 29.2 [21.0, 38.9] | 0.166 | 16 | `outputs/objectnav/` |
| ATLAS's rule (paper), ATLAS's local planner (no navmesh) | 96 | 5.2 [2.2, 11.6] | 0.017 | 23 | `outputs/objectnav_atlaslp_v3/` |
| Our stop rule, ATLAS's local planner (no navmesh) | 96 | 19.8 [13.1, 28.9] | 0.077 | 14 | `outputs/objectnav_atlaslp_v3/` |
| ATLAS's rule (paper), ATLAS's local planner v4 (paper settings + exploration fix) | 96 | 11.5 [6.5, 19.4] | 0.045 | 30 | `outputs/objectnav_atlaslp_v4/` |
| ATLAS's rule + our final drive (paperfinal), v4 | 96 | 11.5 [6.5, 19.4] | 0.056 | 16 | `outputs/objectnav_atlaslp_v4/` |
| Our stop rule, ATLAS's local planner v4 | 96 | 21.9 [14.8, 31.1] | 0.097 | 14 | `outputs/objectnav_atlaslp_v4/` |
| **VLFM, ported to PyTorch 2.7, PyTorch attention fallback** (below) | 96 | **46.9 [37.2, 56.8]** | **0.193** | 11 | `outputs/vlfm/` |

**VLFM vs ours, paired on the same 96 episodes** (`python scripts/report_objectnav.py`; house bootstrap CI, exact McNemar):
follower + our rule −18 pts [−35, −1], 8 / 25, p = 0.0046; ATLAS v4 + our rule −25 pts [−47, −4], 9 / 33, p = 0.00027;
ATLAS v4 + paper rule −35 pts [−58, −12], 3 / 37, p = 2e-8. VLFM is clearly the stronger navigator. It is a whole
system (its own camera, 30° turns, frontier exploration with a BLIP-2 value map, detector-based stop), so this says
our setup is in a sane range (VLFM: 63.6% on all 1,000 HM3D v2 val episodes, CLOSER Table III, with its own code and
libraries; 47% here on our 96-episode single-floor subset under the port; success rule the same official one), not that the stop rule is worse: the stop rule was compared with ATLAS's, with everything else fixed.
**VLFM's own failures are mostly stop failures too:** of its 51 failures, 24 stopped within 1 m of a view point but
not within 0.1 m, and 11 stopped at the wrong place (35 of 51 = 69%); 16 ran out of steps. Same pattern as CLOSER
(stop decision > 90% of VLFM's failures on its own definition).
Selection note (A94): the first full run used the first 12 episodes per house, not ours; those 56 extra episodes
(27 successes) are kept in `outputs/vlfm_firstN/` and not used in any paired number.

False stops = called stop more than 1 m from every goal view point ("stopped at the wrong place" in the report). Success
uses the official 0.1 m rule. Generated from `outputs/objectnav_report/report.json`; typed here, so recheck after any rerun.

## Why VLFM cannot be run as published here

VLFM pins PyTorch 1.12.1 + CUDA 11.3 and habitat-sim / habitat-lab 0.2.4
([pyproject.toml](https://github.com/bdaiinstitute/vlfm/blob/main/pyproject.toml)). The cluster's GPUs (RTX PRO 6000
Blackwell slices, H200) need CUDA 12.x; our environment is PyTorch 2.7.1 + CUDA 12.8 with habitat-sim 0.3.3. The
port: install its four model servers (GroundingDINO, BLIP-2 via LAVIS, MobileSAM, YOLOv7) under PyTorch 2.7, take its
PointNav policy from habitat-baselines 0.3.x, and drive its `ITMPolicyV2` from our own episode loop on the official
episodes. VLFM builds its own obstacle map from depth (no navmesh), which makes it a fair baseline. Results from the
port must be labelled "VLFM, ported to PyTorch 2.7", since library changes may move its numbers.
