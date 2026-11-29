# Closed-loop evaluation

This page describes how the local results of the report are produced: running a scene list through AlpaSim, reading
the scores and reproducing the validation results. The results on the test set (the 1,000 hidden scenes behind the
leaderboard) are computed by the organisers.

| Step | Tool |
|---|---|
| run scenes in the simulator | `scripts/evaluation/run_closed_loop.sh` |
| metrics and paired comparison | `python -m guardltf.evaluation.report` |
| scene lists | `splits/validation.txt` (3,625 scenes), `splits/development.txt` (7,521 scenes), see `splits/README.md` |

## 1. Run a scene list

Requirements:

* an AlpaSim checkout with the challenge code (branch `e2e_challenge`, containing PR #215) and its nuPlan-track data,
  set up as in AlpaSim's `e2e_challenge/starter_kit/README.md`;
* a running driver that serves the AlpaSim driver API: the GuardLTF container or a driver process on the host.

```bash
ALPASIM_DIR=/path/to/alpasim ALPASIM_NUPLAN_ROOT=/path/to/nuplan-track-data \
    scripts/evaluation/run_closed_loop.sh splits/validation.txt runs/guardltf-validation
```

The script cuts the list into parts of `SCENES_PER_RUN` scenes (default 200) and calls the AlpaSim wizard once per
part with the challenge's nuPlan configuration, one rollout per scene with the official simulator, controller and
scorer:

```bash
ALPASIM_DRIVER_HOST=$DRIVER_HOST ALPASIM_DRIVER_PORT=<port> ALPASIM_NUPLAN_ROOT=$ALPASIM_NUPLAN_ROOT \
uv run alpasim_wizard +e2e_challenge_nuplan=dev "scenes.scene_ids=[<ids of the part>]" scenes.limit_to_first_n=0 \
    wizard.log_dir=<output>/partNNN wizard.baseport=<port> "services.renderer.gpus=[<gpu>]"
```

Each part writes `<output>/partNNN/aggregate/results-summary.json`. Parts that already have this file are skipped, so
the same command resumes an interrupted run. The head of the script explains its optional variables (`DRIVER_HOST`,
`DRIVER_PORTS`, `STACKS`, `GPUS`, `SCENES_PER_RUN`, `BASE_PORT`, `CAMERA_CONFIG_DIR`, `CAMERAS`, `WIZARD_ARGS`,
`DRY_RUN`).

* **Several GPUs.** `STACKS=4 GPUS="0 1 2 3"` runs four parts at a time, each with its own renderer, controller and
  runtime. Give every stack its own driver process (`DRIVER_PORTS="6789 6790 6791 6792"`, one driver per port); a
  single port makes all stacks share one driver.
* **Cameras.** The challenge configuration renders eight cameras; the driver reads the front camera only. The runs of
  the report render only that camera, with the camera preset `nuplan_1cam` of py123d-garage v0.2.2: set
  `CAMERA_CONFIG_DIR` to its `src/py123d_garage/evaluation/alpasim/configs` directory.
* **Other container runtimes.** The wizard starts the services with Docker Compose. With
  `WIZARD_ARGS="wizard.run_method=NONE"` it only writes `docker-compose.yaml` into the part directory, and the
  services can be started by other means.

The simulation is repeatable: a repeated run of 1,198 scenes reproduced every per-scene result (report, Appendix A).

## 2. Read the scores

```bash
python -m guardltf.evaluation.report --runs runs/guardltf-validation --scenes splits/validation.txt --name GuardLTF
```

```
scenes: 3625 of 3625 listed, from 21 recording sessions
configuration             scenes  incident  at-fault  off-road  corridor  mean score  km/incident
GuardLTF                    3625        45         7        38         4      0.9569         1.86
```

`--runs` takes one or several runs of one configuration: a `results-summary.json` file, a run directory with
`aggregate/results-summary.json`, or an output directory of `run_closed_loop.sh`. Runs are merged; a scene that occurs
in several runs takes the result of the last one, so a partial re-run can be listed after the run it replaces.

**The score of a scene** is assigned by AlpaSim. It is zero after an at-fault collision, an off-road exit or an exit
from the corridor of 4 m to either side of the human path, and `min(progress / 0.8, 1)` otherwise, where progress is
measured against the human driver.

| Column | Meaning | Field of `results-summary.json` (`rollouts[]`) |
|---|---|---|
| scenes | scenes with a valid result in every configuration given | `score` present and `metrics.offroad` present |
| incident | incident scenes: an off-road exit or an at-fault collision | `metrics.offroad_or_collision_at_fault > 0` |
| at-fault | scenes with an at-fault collision | `metrics.collision_at_fault > 0` |
| off-road | scenes with an off-road exit | `metrics.offroad > 0` |
| corridor | scenes that score zero without an incident (corridor exits) | `score == 0` and no incident |
| mean score | mean scene score | `score` |
| km/incident | distance driven in all scenes, divided by the incident scenes | `metrics.dist_traveled_m` |

**Valid results.** The simulator rejects a few scenes before the rollout starts; such a result has a score of zero
and no metrics, and it is not valid. The lists in `splits/` leave out the scenes that the simulator rejects
(`splits/README.md`); with another AlpaSim version the set may differ. If a listed scene has no valid result in a
run, the tool stops and says how many; `--allow-missing` evaluates on the remaining scenes instead.

**Paired comparison.** With `--baseline`, both configurations are read on the same scenes and one more line is
printed:

```bash
python -m guardltf.evaluation.report --runs runs/guardltf-validation --baseline runs/ltf-validation \
    --scenes splits/validation.txt --name GuardLTF --baseline-name LTF
```

```
paired LTF -> GuardLTF: mean score +0.0207, 95% interval [+0.0100, +0.0281] (bootstrap over 21 recording sessions, 10000 resamples); score up in 411 scenes, down in 176
```

* The difference is the mean scene score of the candidate minus that of the baseline.
* Scenes of one recording session are not independent. The interval is a percentile bootstrap over whole recording
  sessions: each of the 10,000 resamples draws as many sessions as there are, with replacement, and takes the summed
  differences divided by the number of scenes drawn. The session of a scene is its id without the
  `_<start>_<end>-<hex>` suffix (`guardltf.evaluation.results.session_of`).
* "up" and "down" count the scenes whose score changes by more than 0.001.
* `--seed` takes one or several integers (default 20261113) and `--resamples` the number of resamples.

## 3. Reproduce the validation results

With runs of the public LTF planner (the driver of py123d-garage without changes), of GuardLTF (safeguards) and of GuardLTF on
`splits/validation.txt`:

```bash
python -m guardltf.evaluation.report --runs runs/guardltf-validation --baseline runs/ltf-validation \
    --scenes splits/validation.txt --name GuardLTF --baseline-name LTF --seed 20261113 3962183690
python -m guardltf.evaluation.report --runs runs/guardltf-validation --baseline runs/safeguards-validation \
    --scenes splits/validation.txt --name GuardLTF --baseline-name "GuardLTF (safeguards)" --seed 20261113 4072732144
```

On the per-scene results of the report this prints the numbers of Table 1 and the paired differences of Section 4:

| Configuration | Incident scenes | At-fault collisions | Mean score | km per incident scene |
|---|---:|---:|---:|---:|
| LTF, public checkpoint | 103 | 11 | 0.9362 | 0.79 |
| GuardLTF (safeguards) | 90 | 10 | 0.9240 | 0.91 |
| GuardLTF | 45 | 7 | 0.9569 | 1.86 |

| Comparison | Mean score difference | 95 % interval | Scenes up / down |
|---|---:|---|---:|
| LTF -> GuardLTF | +0.0207 | [+0.0101, +0.0281] | 411 / 176 |
| GuardLTF (safeguards) -> GuardLTF | +0.0329 | [+0.0185, +0.0477] | 319 / 56 |

* **Seeds.** The intervals of the report use the seed sequences of the commands above. With the default seed the
  bounds move in the fourth decimal: [+0.0100, +0.0281] and [+0.0183, +0.0479].
* **Ablation steps.** The rows between GuardLTF (safeguards) and GuardLTF (Tables 1 and 6) re-run only the scenes that a step
  can change and take the other scenes from the configuration below (report, Appendix F). Listing the full run first
  and the partial re-run after it in `--runs` gives such a row.
