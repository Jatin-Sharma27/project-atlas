# When Should a Language-Guided Robot Stop?

**Reproducing ATLAS Navigator and making its "found it" decision reliable**

Jatin Sharma, Prasham Sheth · Plaksha University · Course project, December 2026

📄 **Report:** [`docs/report/atlas_report.pdf`](docs/report/atlas_report.pdf) (LaTeX source: [`atlas_report.tex`](docs/report/atlas_report.tex))

---

## Summary

[ATLAS Navigator](https://arxiv.org/abs/2502.20386) (Ong et al.) lets a robot with no prior map take a task in words,
build a 3D Gaussian-splatting map that carries language features, and drive to the relevant place. It ends a task the
first time a small vision-language model (LLaVA-OneVision 0.5B) answers "yes" to *"Is there a {task} in this image?"*.
The paper never measures whether that decision is correct.

We reproduced ATLAS without ROS in the Habitat simulator, where ground truth is known, and found that this **stop
decision is the main reason tasks fail**: the robot declares success at the wrong object, or from too far away. We
replaced it with a rule that checks the candidate before stopping (look at the candidate rather than the whole room,
from a fixed distance, twice), using the same models. Mapping, planner, exploration and episodes are held fixed.

## Key results

| Test | ATLAS's stop rule | Our stop rule | Paired difference |
|---|---|---|---|
| Three unseen houses (54 episodes, 2 m success) | 35% | 71% | **+35 pts**, p = 0.0002 |
| HM3D scene 00824, the paper's scene (18 episodes) | 17% | 61% | **+44 pts**, p = 0.008 |
| Official HM3D ObjectNav v2 val, Habitat path follower (96 episodes) | 12% | 29% | **+18 pts**, p = 0.002 |
| Official HM3D ObjectNav v2 val, ATLAS's own planner, paper settings (96 episodes) | 12% | 22% | **+10 pts**, p = 0.041 |
| Pooled over three independent benchmark runs | | | **+14 pts**, p = 1.1 × 10⁻⁵ |

Also reported:

- **Reproduction:** the paper's collision-check scaling, collision radius and rendering claims reproduce. The GPU-memory
  table reproduces only partially.
- **Negative result:** adding the same check inside VLFM, a stronger published navigator, gives no gain
  (+1 pt, p = 1.0, pre-registered).
- **Limitation of ATLAS:** its 24-dimensional PCA compression of CLIP features causes an 8× loss in 3D segmentation
  mIoU on Replica compared with the uncompressed features.

All statistics are paired on identical episodes (McNemar tests, bootstrap confidence intervals over houses).
[`docs/claims.md`](docs/claims.md) gives the source file for every number.

## Repository layout

| Path | Contents |
|---|---|
| `atlas_sim/` | ROS-free port of ATLAS into Habitat-Sim: mapper, language features, planners, VLM stop rules, metrics |
| `third_party/atlas/` | Core of the released ATLAS code (BSD-3), adapted to run without ROS |
| `third_party/mpl_py/` | ATLAS's motion-primitive local planner (vendored, see `UPSTREAM.txt`) |
| `third_party/hovsg_eval/` | HOV-SG's segmentation metric, used to score 3D segmentation |
| `scripts/` | Experiment runners (`run_objectnav.py`, `run_vlfm.py`, `run_eval.py`, ...), statistics and report builders |
| `hpc/` | Slurm job scripts and environment setup for the GPU cluster |
| `data/` | Task definitions, labelled targets and ObjectNav episode lists |
| `models/` | PCA bases refit on Replica scenes |
| `labelling/` | Blind-labelling sheets for the abstract-task extension |
| `tests/` | Unit tests for the planner and stop logic |
| `docs/` | Report, claims with sources, engineering log, design notes, presentation |

## Documentation

- [`docs/report/atlas_report.pdf`](docs/report/atlas_report.pdf): the full report
- [`docs/claims.md`](docs/claims.md): every claim with its result file and verdict
- [`docs/engineering_log.md`](docs/engineering_log.md): every failure, fix and result, in order
- [`docs/stop_rule_design.md`](docs/stop_rule_design.md): design of the check-before-stopping rule
- [`docs/rounds.md`](docs/rounds.md): experiment rounds and pre-registrations
- [`docs/limitations_and_extensions.md`](docs/limitations_and_extensions.md): limitations and the abstract-task extension
- [`docs/published_baselines.md`](docs/published_baselines.md): comparison with published numbers
- [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md): how to run experiments and watch episodes live

## Running

The experiments need a CUDA GPU, Habitat-Sim and the HM3D / Replica datasets, which must be downloaded under their
own licences. Environment setup is in `hpc/setup_env.sh` (Python dependencies: `requirements-hpc.txt`).
[`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md) gives full instructions, including how to replay a finished episode on a
laptop without a GPU.

```bash
# Frame-conversion and planner checks (CPU only: numpy, networkx)
python tests/test_logic.py

# Local-planner and semantics tests (need PyTorch, as in the cluster environment)
python tests/test_local_planner_synthetic.py
python tests/test_merged_softmax.py
```

Run outputs (`outputs/`, videos) are not stored in the repository because of their size.

## Acknowledgements

This project builds on the released code of ATLAS Navigator (BSD-3-Clause, see `third_party/atlas/LICENSE`), the
`mpl_py` motion-primitive planner, HOV-SG's evaluation code, VLFM, CLIP-DINOiser, LLaVA-OneVision and Habitat-Sim.
Experiments ran on the Plaksha University HPC cluster.
