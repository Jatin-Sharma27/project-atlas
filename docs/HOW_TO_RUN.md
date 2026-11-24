# How to run and watch everything yourself

All commands run from the project folder in Git Bash. Cluster jobs use the `plaksha` SSH alias and the course
account. Each GPU job counts toward the 30 GPU-hours a month, and the course allows **one GPU job at a time**, so a live
run waits until your other jobs finish.

## 1. Watch the robot live (GPU, on the cluster)

```bash
hpc/live.sh --scene 00824-Dd4bFSTQ8gi --task rest --rule ours+llm --seed 1
```

What happens:

1. It pushes the code and submits `hpc/live.sbatch` (one GPU slice, at most 40 min).
2. It waits for the job to start, opens an SSH tunnel and opens **http://localhost:8765** in your browser.
3. The page shows every frame as it is made:
   - camera
   - CLIP heatmap (how well each pixel matches the task words)
   - what LLaVA's answer rests on (the magenta box marks the crop it was asked about)
   - top-down map with the path and goals
   - a live graph
   - a status panel: step, mode, distance to the nearest answer, CLIP score, last LLaVA P(yes)
   - the event log
4. At the end the page and the terminal show the metrics, each with its source.

Ctrl+C stops the run and copies the results to `outputs/live/<episode>/`. They are:

- `video.mp4`
- `final.jpg`
- `timeline.png`: distance, CLIP and LLaVA P(yes) over time
- `llava.png`: every question LLaVA was asked
- `results.md` and `result.json`

Options:

| option | values |
|---|---|
| `--scene` | `00824-Dd4bFSTQ8gi` (the paper's house) or any of the new houses: `00813-svBbv1Pavdk`, `00827-BAbdmeyTvMZ`, `00848-ziup5kvtCCR`, `00853-5cdEh9F2hJL`, `00871-VBzV5z6i1WS`, `00876-mv2HUxq3B53`, `00880-Nfvxx8J5NCo` |
| `--task` | a task id: `rest wash cold meal toilet cook work warm`; or a labelled object such as `sofa`; or any phrase (then no success scoring) |
| `--rule` | `paper` (ATLAS's rule), `ours` (check before stopping), `ours+llm` (+ the LLM's object words), `ours+llm+fit` (+ only the words the 1.5B model scored as a good fit), `paper+llm` |
| `--words "a,b,c"` | your own object words for a `+llm` rule |
| `--seed` | start position (0, 1, 2 are the starts used in the reports) |
| `--slow 0.1` | seconds of pause per frame, to watch more easily |
| `--steps` | step limit (reports use 400) |

Examples worth watching:

| what you will see | command |
|---|---|
| the paper's rule stopping at the wrong place | `hpc/live.sh --task cook --rule paper --seed 0` |
| our rule checking twice, then finding the stove | `hpc/live.sh --task cook --rule ours+llm --seed 0` |
| a correct check of a wrong word (it stops at a couch for "warm up") | `hpc/live.sh --task warm --rule ours+llm --seed 0` |
| a new house | `hpc/live.sh --scene 00853-5cdEh9F2hJL --task cook --rule ours+llm+fit` |

## 2. Replay a finished episode (no GPU, on your laptop)

```bash
python scripts/live.py --replay outputs/part2/step4/00824-Dd4bFSTQ8gi_rest_s0_ours+llm.json
```

This opens the same page, fed from the saved episode, and writes the same graphs and results.

## 3. Browse all results

```bash
python scripts/part2_gallery.py        # -> outputs/part2/index.html
```

The page has every report with its metric sources, every plot, and one row per episode with:

- the outcome
- the words given
- a timeline graph
- the video
- the final frame
- every LLaVA question as a heatmap tile

## 4. Rebuild the reports (CPU, seconds)

| report | command | output |
|---|---|---|
| Step 4 (LLM words, 00824) | `python scripts/part2_step4_report.py` | `outputs/part2/step4/report.md` |
| 7 new houses | `python scripts/part2_scenes_report.py` | `outputs/part2/scenes/report.md`, `outputs/plots/part2_scenes_*.png` |
| word pruning by task fit | `python scripts/part2_fit_report.py` | `outputs/part2/fit/report.md`, `outputs/plots/part2_fit_effect.png` |
| demo videos with timestamped notes | `python scripts/part2_demo.py` | `docs/presentation/demo_videos/` |

## 5. Re-run the experiments (cluster)

| what | submit |
|---|---|
| reproduction of the paper (Table 6, Fig. 15, render quality, segmentation, Fig. 12) | `ssh plaksha 'cd /tmp && sbatch --chdir=$HOME/project-atlas' < hpc/reproduce.sbatch` |
| one new house, 3 rules | `ssh plaksha "cd /tmp && sbatch --chdir=\$HOME/project-atlas --export=ALL,SCENE=00853-5cdEh9F2hJL" < hpc/part2_scenes.sbatch` |
| word pruning, some houses | `ssh plaksha "cd /tmp && sbatch --chdir=\$HOME/project-atlas --export=ALL,HOUSES='00827-BAbdmeyTvMZ 00848-ziup5kvtCCR'" < hpc/part2_fit.sbatch` |
| task-fit scores of the small LLMs (CPU only, no GPU hours) | `ssh plaksha 'cd /tmp && sbatch --chdir=$HOME/project-atlas' < hpc/task_fit.sbatch` |

To fetch results:

```bash
ssh plaksha 'cd /tmp && srun -A courses -q course -p rtx -c 1 --mem=1G -t 00:03:00 tar -cf - -C $HOME/project-atlas outputs/part2' | tar -xf -
```

## Where the reasoning is

| document | what it covers |
|---|---|
| `docs/stop_rule_design.md` | the check-before-stopping logic, why each step exists, and related work |
| `docs/limitations_and_extensions.md` | the paper's limitations in simulation, the reproduction, and the task-fit direction, all within the robot's hardware budget |
| `docs/rounds.md` | every experiment in order |
| `docs/engineering_log.md` | every problem found and how it was fixed |
