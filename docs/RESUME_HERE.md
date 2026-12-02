# Resume here (updated 2 Dec 2026)

## 2 Dec (evening): VLFM DONE on matched episodes (A94); everything updated

- VLFM, ported: **45/96 = 47% [37, 57], SPL 0.193** on exactly ATLAS's 96 episodes (18736-39 + rerun 19345 after the
  first-N selection bug). 18 pts above our best arm (follower + ours, p = 0.005). 35 of its 51 failures are stops.
  Extra first-N episodes in `outputs/vlfm_firstN/` (unused).
- Updated + republished: published_baselines, claims, deck v2 slides 16-17, Q&A Q7, study guide s.17, journey st. 10.
- Running: noise repeat on Prasham (19333 running since 17:39, 19334 queued) -> `outputs/objectnav_atlaslp_v3_repeat`;
  then `python scripts/robust_stats.py` ("Noise repeat" section) and update A90/A93, slide 17 row, study guide.
- Proposed next (user said the reproduction is weak): Table 4 on the paper's 5 ScanNet scenes (needs user to sign
  the ScanNet terms), Table 6 no-submaps diagnosis (no GPU first), Fig. 12 retrieval on ScanNet.

## 2 Dec: A86 v4 runs DONE and reported (A92); VLFM fixed and re-testing (A91)

- All v4 jobs completed (Prasham 18724-31, Jatin 18732-35); 288 episode JSON copied to `outputs/objectnav_atlaslp_v4/`;
  `python scripts/report_objectnav.py` has the new rows. Headline: final drive alone +0 pts (p = 1.0); **our check
  alone +10 pts [+6, +16], 15 / 5, p = 0.041, houses 7 / 0** (fragile: one flipped win loses p < 0.05).
- VLFM: 3 bugs fixed (A91: GroundingDINO `_C` -> `hpc/vlfm_patch_gdino.sh`; observations on GPU; no manual
  `policy._reset()`, which had left the target name empty). Smoke 19330 works (1 of 2 success). Full jobs 18736-39
  RELEASED 2 Dec, run one at a time -> `outputs/vlfm`; then copy JSON back and `python scripts/report_objectnav.py`
  (VLFM arm + VLFM-vs-ours rows added).
- Robustness stats (A93): `python scripts/robust_stats.py` -> pooled over 3 runs +14.2 pts, p = 1.1e-5.
- Waiting on the user: noise repeat on Prasham's account (~5 GPU-h; blocked without explicit OK); Vaibhav's
  follower-ablation results (18740-42) need access approval.
- Still to update with A92: claims (`scripts/build_claims.py`), deck v2 slides 16-17, Q&A, study guides, journey
  station 10, `docs/published_baselines.md`. Noise repeat (Mohil, 18749/50) still crashed, resubmit only on ask.


## 1 Dec: tests read, full runs submitted (engineering log A87-A89)

- Tests 18475 + 18471 both ran (same config) and DISAGREED (A87): runs are not deterministic across nodes.
  JSON in `outputs/objectnav_v4_test/` and `outputs/objectnav_v4_test_copy18471/`.
- VLFM test 18476 crashed on `action_space` (A88); fixed in `scripts/run_vlfm.py`; second bug (PointNav config) fixed in `atlas_sim/vlfm_compat.py`; smoke test **18747** (jatin).

| jobs | account | what | output |
|---|---|---|---|
| 18747 | jatin (`plaksha`) | VLFM smoke test (2nd; 18723 found a 2nd bug), 00824, 2 episodes | `outputs/vlfm_test` |
| 18736-18739 | jatin | VLFM full, 2 houses per job, **HELD**: `scontrol release 18736 18737 18738 18739` once 18747 runs episodes; else `scancel` | `outputs/vlfm` |
| 18732-18735 | jatin | v4 ATLAS planner, rule `paperfinal`, 2 houses per job | `outputs/objectnav_atlaslp_v4` |
| 18724-18731 | prasham (`plaksha2`) | v4 ATLAS planner, rules `paper ours`, one house per job | `outputs/objectnav_atlaslp_v4` |
| 18749, 18750 | mohil (`plaksha4`, general) | **noise repeat (A90)**: v3 config, rules paper + ours, houses 00813 / 00853, ~5 GPU-h | `outputs/objectnav_atlaslp_v3_repeat` |
| 18740-18742 | vaibhav (`plaksha3`, general) | follower ablation, rule `paperfinal` | `outputs/objectnav` |

Check: `ssh plaksha 'squeue -u $USER'` (same for plaksha2, plaksha3); logs in `~/project-atlas/logs/objnav-<job>-*.log`,
`logs/vlfm-<job>.out`, `logs/vlfm-servers-<job>/`. A job that hits 4 h: resubmit the same command (episodes resume).
Noise repeat submitted (A90): compare with `outputs/objectnav_atlaslp_v3/` per episode.


**Status check 1 Dec (later):** 18732-34 (jatin) and 18724-27 (prasham) COMPLETED; 18735 and 18728 running; 18729-31,
18747, 18740-42 queued; VLFM 18736-39 still held. **Noise repeat 18749/18750 FAILED in seconds** (no GPU hours used):
`run_objectnav.py:92 glob(*.basis.glb)[0] IndexError` + `gpus=0`. Likely cause, not yet checked: ATLAS_SHARED_USER not
exported and GPU request missing on general QOS. Fix + resubmit only after asking the user.

## Earlier save (30 Nov), kept for reference

## Next steps

1. Read the two tests. ObjectNav: no crash/OOM; `paperfinal` ends with "VLM yes (paper rule) + final approach" and drives up;
   v4 looks at frontiers (fewer 'explored everything' than A83's 2/8 diag). VLFM: all 4 servers up (GroundingDINO saw no
   GPU in job 17042; servers now start staggered), episodes finish.
2. Full runs (Vaibhav agreed; user approved):
   - ATLAS planner v4, 8 houses, `RULES="paper paperfinal ours"`, `LP=atlas QUANT=4bit SEQ=1 LIMIT=12`,
     `EXTRA="--local-map-radius 10 --region-rel 0 --object-rel 0 --replan-every 5 --explore-v4"`,
     `OUTROOT=outputs/objectnav_atlaslp_v4`, 48 GB slice, one house per job (~3-4 h). ~26 GPU-h.
   - Follower ablation: `RULES=paperfinal`, `LP=navmesh`, `OUTROOT=outputs/objectnav`, `QUANT=4bit`, `LIMIT=12`. ~6 GPU-h.
   - VLFM: `hpc/vlfm_eval.sbatch`, 8 houses, `LIMIT=12`, `OUTROOT=outputs/vlfm`. ~6-8 GPU-h.
   - General accounts (`--account=general --qos=general`, `ATLAS_SHARED_USER=jatin.sharma.ug23`): vaibhav, mohil
     (`plaksha4`) at most 10-12 GPU-h each (Kunal removed 30 Nov: job cancelled, files, key and access removed) (unknown whether general use is free; ask admins).
     Jatin (`plaksha`) and Prasham (`plaksha2`) reset 1 Dec: course QOS, up to ~25 h each. **Never use H200.**
3. Copy back JSON only, then `python scripts/report_objectnav.py` (new rows: paperfinal, 'final drive alone',
   'our check alone', v4 vs v3). Check the A86 predictions; update A86, L13, A85 status, slides (new slide for the
   ablation + v4), claims (`scripts/build_claims.py`), Q&A sheet, study guide, journey page station 10,
   `docs/published_baselines.md` VLFM row.

## Published pages (sources in `docs/artifact_sources/`)

- Journey (stations 0-10): https://claude.ai/artifact/Ta2b8yViTexQjpv95nGBcJ
- Q&A sheet: https://claude.ai/artifact/1jxk9SdaCUtNDZKueXcttV
- Study guide: https://claude.ai/artifact/8g52e1P9PF4BohxEoDq7gT
- Docs page: https://claude.ai/artifact/TPgEww7pdNDWHdevBmWHJy

## Code state

All committed on `main` (last commits: CLOSER citation + ablation/A85/v4 code 818e989, A86 f86dc4a, VLFM b09aa19).
New code is off by default, so earlier results reproduce. Latest code copied to all five accounts' `~/project-atlas`.
