# Resume here (saved 30 Nov 2026, ~08:30 IST, before a PC restart)

## Running / queued on the cluster (they continue while the PC is off)

| job | account (ssh alias) | what | status at save |
|---|---|---|---|
| 18475 | jatin (`plaksha`, course QOS) | ObjectNav test: house 00871, 4 episodes, rules `paperfinal ours`, ATLAS planner, paper settings + `--explore-v4` -> `outputs/objectnav_v4_test` | pending (priority) |
| 18476 | jatin (`plaksha`) | VLFM test: 00824, 2 episodes -> `outputs/vlfm_test` | pending |
| 18471 | vaibhav (`plaksha3`, general) | copy of the ObjectNav test | pending |
| ~~18474~~ | kunal | cancelled (Kunal removed from the project, 30 Nov) | - |

Keep whichever copy of each test starts first; cancel the other.

Check: `ssh plaksha 'squeue -u $USER'` (same for plaksha3, plaksha5); logs in `~/project-atlas/logs/objnav-<job>-*.log`,
`logs/atlas-vlfm-<job>.out`, `logs/vlfm-servers-<job>/`.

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
