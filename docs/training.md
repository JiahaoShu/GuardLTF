# Training

GuardLTF trains two components: the [road-boundary-aware decoder](#road-boundary-aware-decoder) (report, Section 3
and Appendix C, Table 4) and the [near-field detector](#near-field-detector) (report, Section 3 and Appendix D.2,
Table 5). Each has one command-line tool with one command per step, `scripts/training/decoder.py` and
`scripts/training/detector.py`; `--help` lists the arguments of every command. Install the package with
`pip install -e ".[train]"` (torch, transformers, Pillow).

## Road-boundary-aware decoder

The decoder is a fine-tuned copy of the trajectory decoder of the Latent TransFuser (LTF) planner. The backbone and
every other weight of the planner stay frozen; only `planning_decoder.*` is trained. Three training runs share one
code path, and all of them start from the public decoder weights:

| Run (`--run`) | Training data | Use |
|---|---|---|
| `final` | recorded frames and the rollouts of both iterations | the **final decoder**, the decoder of GuardLTF |
| `intermediate` | recorded frames and the rollouts of the first iteration | drives the second iteration of the rollout collection |
| `preliminary` | recorded frames only | the **preliminary decoder** of the ablation (GuardLTF (+decoder) in Table 1) |

| Step | Command of `decoder.py` | Code in `guardltf/training/decoder/` | Environment |
|---|---|---|---|
| frame cache | cache builder of py123d-garage | (upstream) | py123d-garage, CPU |
| frame index | `index-frames` | `data.py`, `labels.py` | py123d-garage, CPU |
| frame rows (label rasters) | `label-frames` | `labels.py`, `boundary.py` | AlpaSim base image, CPU |
| rollouts in the simulator | `scripts/evaluation/run_closed_loop.sh` | (see `docs/evaluation.md`) | AlpaSim, GPU |
| recorded planner inputs of the rollouts | `record-rollouts` | `data.py` | py123d-garage driver, GPU |
| rollout rows (rasters, road users, failures) | `label-rollouts` | `labels.py`, `road_users.py` | AlpaSim base image, CPU |
| output of the public decoder per row | `reference` | `planner.py` | py123d-garage, GPU |
| training | `train` | `train.py`, `losses.py`, `data.py` | py123d-garage, one GPU |
| export | `export` | `train.py` | torch, CPU |

`scripts/training/decoder_frames.sh` chains the steps on recorded frames and trains the preliminary decoder;
`scripts/training/decoder_rollouts.sh` chains the steps on rollouts and trains the intermediate and the final decoder.

### Loss

    L = lambda_s L_state + lambda_l L_len + lambda_h L_h + lambda_a L_a

The decoder is a flow model. From the backbone features it integrates a velocity field over a fixed number of Euler
steps (eight in the public configuration) to a normalised end state and decodes this state into two plan
representations: the *action plan* (accelerations and curvatures rolled out with a unicycle model) and the *path plan*
(waypoints placed on the predicted path). The driver serves the action plan below 8 m/s and the path plan from 8 m/s
on; the plan served at the speed of a row is its *served plan*, the other one its *other plan*. `planner.py` repeats
the public integration with gradients.

* **L_state** (weight 90): mean squared difference between the normalised end state and that of the public
  decoder, averaged over the rows with weight 0.25 on hinge-active rows and 1 on all others.
* **L_len** (weight 18): mean squared difference of the cumulative arc length of the served plan and of the public
  decoder's served plan over the plan steps of the first 4 s.
* **L_h**, the boundary hinge (weight 30 for the final decoder, 100 for the preliminary decoder):
  `sum w_k max(0, m - d_k) / sum w_k` with m = 0.15 m. d_k is the signed distance of the planned footprint to the
  drivable-area boundary at plan step k: the label raster is read by bilinear interpolation at 83 sample points of
  the footprint (5.176 m x 2.297 m, its centre 1.461 m ahead of the rear axle) and the samples are combined by a soft
  minimum with a temperature of 2 cm. The time weights w_k are 1 up to 3 s, 0.5 from 3 to 4 s and 0 after. The sums
  run over all rows of the batch on which the hinge is allowed and over the steps whose footprint lies inside the
  raster window.
* **L_a**, the road-user hinge (final decoder only, weight 30): for every rollout row
  `sum_k w_k max(0, m_a - d_k) / sum_k w_k` with m_a = 0.5 m, the same time weights and the fixed normaliser
  `sum_k w_k = 35`, averaged over the rollout rows of the batch. Here d_k is the distance of the footprint samples to
  the nearest of up to four road-user boxes at the time of step k (soft minimum, temperature 5 cm).

Both hinges act on the served plan with weight 1 and on the other plan with weight 0.5. The boundary hinge is
*allowed* on a row when the ego speed is at least 1 m/s and the recorded human drive itself stays on the mapped
drivable area for 3 s (a human drive that leaves it marks a map artefact or a driveway entry). A row is
*hinge-active* when the hinge is allowed and the served plan of the public decoder comes closer to the boundary than
m + 0.20 m within 4 s. Rows on which the ego vehicle does not start on the drivable area (car parks) and rows with a
non-finite output of the public decoder are never drawn.

The road-user hinge is off on a plan step (`road_users.py`) when the ego speed at the replan is below 1 m/s, when
the recorded human drive passes the same road users closer than m_a, when full braking (6 m/s^2) from the replan
still ends in an overlap within 1 s, when no road user is admissible (closer than 30 m to the reference pose and
not behind its rear axle), or when the step lies outside the recorded drive.

### Settings

`train.py` holds the settings as dataclasses; `final()`, `intermediate()` and `preliminary()` return the three runs.

| | Final decoder | Intermediate decoder | Preliminary decoder |
|---|---|---|---|
| rows per batch | 24 random + 8 hinge-active frames, 32 rollout rows (16 near a failure) | as the final decoder | 48 random + 16 hinge-active frames |
| rollouts | both iterations | first iteration | none |
| lambda_s, lambda_l | 90, 18 | 90, 18 | 90, 18 |
| lambda_h (m = 0.15 m) | 30 | 30 | 100 |
| lambda_a (m_a = 0.5 m) | 30 | 0 | 0 |
| exported weights | step 2,000, factor 0.75 | step 2,000, factor 0.75 | step 4,000, not interpolated |

Common to all runs: 4,000 AdamW steps, peak learning rate 1e-5 with a linear warm-up over 200 steps and a cosine
decay to zero, betas (0.9, 0.999), no weight decay, gradient norm clipped to 1.0, batch size 64, bfloat16 autocast
of the backbone and of the decoder with a float32 flow state, seed 20261105, weights saved after 2,000, 3,000 and
4,000 steps. The whole planner stays in eval mode, so the batch-norm statistics of the frozen parts do not move.
A rollout row is *near a failure* when its replan lies between 3.0 s and 0.5 s before the first off-road exit,
at-fault collision or lateral exit from the corridor of its rollout.

### Recorded frames

```bash
export LTF_DIR=/path/to/ltf-base-joint64-68M/posttrain CACHE_STORE=<store> WORK=/path/to/work
export MAP_CACHE=$ALPASIM_NUPLAN_ROOT    # the data of the nuPlan track; it contains nuplan_test/maps
for step in index labels reference; do scripts/training/decoder_frames.sh $step; done
```

* **Frame cache.** Build the cache of py123d-garage v0.2.2 for the split `nuplan_train` of the 123D conversion of
  nuPlan with one anchor per second and the filters of the public training recipe (see the training documentation of
  py123d-garage for the cache builder); `data.frame_source` defines the source. The decoders of the report use
  271,408 frames of 1,038 logs.
* **Frame index** (`index`) lists the key `<log>/<scene id>`, the map location, the world pose of the rear axle, the
  ego speed and the recorded future of every cached frame. `FORBIDDEN` (`--forbidden-logs`) takes a list of logs that
  must not be trained on; pass the logs of your evaluation scenes.
* **Frame rows** (`labels`). For every log, `labels.DrivableArea` builds the drivable area that the off-road metric of
  AlpaSim uses, with the functions of the simulator's scorer: the union of the lane polygons and of the seam-closed
  union of the road areas. For every frame the area is clipped to a window around the ego vehicle (x from -8 to 88 m,
  y from -24 to 24 m in the ego frame, 0.2 m cells) and the signed distance at the cell centres is stored as int8 in
  steps of 2.5 cm, clipped to 3.175 m, together with the margins of the recorded human drive. This step needs the
  AlpaSim packages (`eval`, `trajdata`) and the trajdata map cache of the nuPlan track.
* **Reference output** (`reference`): the public decoder's end state and its two plans for every row, in the numerical
  regime of the training forward, with the margins of both plans on the row's raster.

`for step in train export; do scripts/training/decoder_frames.sh $step; done` trains the **preliminary decoder** on
these rows and writes `$WORK/decoder_preliminary/model_0.pth`. The final decoder does not need it.

### Closed-loop rollouts and the final decoder

The final decoder also trains on replans of closed-loop rollouts of our own system, so that it sees the states that
the policy itself reaches. The rollouts are collected in two iterations, on development scenes of the 23 recording
sessions that hold no validation scene (`splits/README.md`):

1. rollouts of **GuardLTF (safeguards)**, in which the public decoder plans every replan: 6,333 rollouts, 134 of them with an
   off-road exit. The intermediate decoder is trained on the frames and on these rollouts;
2. rollouts of the system with the intermediate decoder as its second decoder: 4,781 rollouts. Together with the
   first iteration: 11,114 rollouts with 111,140 replans (ten per rollout), 171 of them with an off-road exit.

The final decoder is then trained from the public weights on the frames and on the rollouts of both iterations.

```bash
# iteration 1: roll out the scenes with GuardLTF (safeguards) (docs/evaluation.md), then train the intermediate decoder
scripts/evaluation/run_closed_loop.sh <scene list> runs/rollouts-1
export RUN=intermediate ROLLOUT_RUNS="runs/rollouts-1"
for step in record labels reference train export; do scripts/training/decoder_rollouts.sh $step; done

# iteration 2: roll out with decoder_gate.weights = $WORK/decoder_intermediate/model_0.pth, then train the final decoder
scripts/evaluation/run_closed_loop.sh <scene list> runs/rollouts-2
export RUN=final ROLLOUT_RUNS="runs/rollouts-1 runs/rollouts-2"
for step in record labels reference train export; do scripts/training/decoder_rollouts.sh $step; done
```

* **Recorded planner inputs** (`record`). A rollout log holds every message the driver received. Replaying the
  messages in log order through the driver service of py123d-garage reproduces, at every replan, the backbone
  features that the planning decoder saw. They are stored as float16 together with the ego speed, the route target
  points and the plan the system served at the replan.
* **Rollout rows** (`labels`), one per replan: the label raster built from the local map of the scene; the boxes of the
  up to four nearest admissible road users at the time of every plan step, in the ego frame of the replan (the other
  road users replay their recorded motion, so their future is known; the shrink that the scorer applies to their
  boxes, 2 % in the challenge configuration, is undone); the mask of the road-user hinge; and the failure of the
  rollout from `metrics.parquet`.
* **Withheld scenes.** A rollout has *failed* when it ends with an off-road exit, an at-fault collision or a lateral
  exit from the corridor, or covers less than 80 % of the human distance. A fifth of the scenes with a failed rollout
  is kept out of training together with all their rollouts, to compare checkpoints on. The choice is seeded
  (`data.choose_withheld_scenes`); `WITHHELD` (`--withheld-scenes`) takes an explicit list, and the training writes
  the list it used to `withheld_scenes.txt`.

### Export

The `export` step writes `$WORK/decoder_final/model_0.pth`:

```bash
python scripts/training/decoder.py export --run final --public $LTF_DIR/model_0.pth --weights-dir $WORK/final \
    --out $WORK/decoder_final/model_0.pth
```

The exported weights are `public + factor * (trained - public)` for every parameter of the planning decoder, with the
step and the factor of the run (step 2,000 and factor 0.75 for the final decoder). The output is a copy of the public
checkpoint in which only these tensors are replaced; `config.yaml` is copied next to it. Copy it to
`checkpoints/road_boundary_decoder.pth`, the default of `decoder_gate.weights` in `configs/guardltf.yaml`.

### Compute

Measured on NVIDIA H100 GPUs:

| Step | Cost |
|---|---|
| frame cache, 1,038 logs, about 23 GB | under 30 min on 14 CPU cores |
| frame rows and reference output of 271,408 frames | about 20 min on 112 CPU cores and 8 GPUs |
| one training run, 4,000 steps | under 30 min on one GPU (0.36 s per step on frames only) |
| rollouts for the final decoder | about 80 GPU-hours of simulation |

The rollout rows are held in memory during training: about 140 kB of backbone features per replan in float32,
16 GB for 111,140 replans.

## Near-field detector

The near-field detector is the camera network of the free-space creep: it tells whether the road right ahead of a held
car is free.

| Step | Command of `detector.py` | Code in `guardltf/training/detector/` |
|---|---|---|
| data set from stored rollouts | `build` | `dataset.py`, `labels.py` |
| training | `train` | `train.py`, `model.py` |
| evaluation (Table 5 of the report) | `evaluate` | `train.py` |
| export for the driver | `export` | `model.py` |

### Network and decision

* **Encoder**: SegFormer MiT-B0, initialised from the public checkpoint
  `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (NVIDIA Source Code License, non-commercial).
* **Head**: 1x1 convolutions of the two coarsest feature maps (strides 16 and 32), joined at stride 16, a 3x3
  convolution, average pooling to a 4 x 7 grid and two linear layers. The grid keeps positions, because the image row
  of a vehicle's ground contact is its distance.
* **Eight ordered outputs**: "the gap ahead of the bumper is at least 2, 3, 4, 5, 6, 8, 10, 15 m". The first logit is
  free; every further logit is the previous one minus a positive step, so a larger distance is never more likely
  than a smaller one.
* **Input**: the crop u 330-1590, v 360-1080 of the 1920 x 1080 front-camera frame (`CAM_F0`), resized to
  448 x 256 with antialiased bilinear interpolation and rounded to uint8. The crop is symmetric about the centre
  column of the image.
* **Operating point**: the road counts as free when the logit of "gap of at least 8 m" exceeds 3.5
  (`DetectorConfig.free_distance_m`, `DetectorConfig.logit_threshold` in `guardltf/config.py`).

### Data

The frames are rendered by the simulator in closed-loop rollouts and stored in the rollout logs
(`rollouts/<scene id>/<rollout id>/rollout.asl`), as written by `scripts/evaluation/run_closed_loop.sh`; the labels
come from the simulator's boxes and poses of all actors in the same logs. `labels.py` reads the logs with a small
protobuf wire-format reader of its own, so the data set can be built without the simulator packages; it needs the
camera frames that were sent to the driver (log entries `driver_camera_image`), the actor poses of every simulation
step and the box sizes of the rollout's metadata. The detector of the report is trained on 123,811 frames of 11,261
rollouts of our system on 136 log files of the public scenes, with up to 11 frames per rollout (one every 0.5 s).

Labels of a frame, at the time it was rendered for (its start time, 17 ms before the simulation step it belongs to):

* **Gap ahead of the bumper** (`gap_m`): the distance from the front bumper to the nearest actor box that overlaps
  the straight corridor ahead. The corridor is as wide as the car plus 0.3 m on each side and 100 m long, in the
  frame of the pose the frame was rendered from. Actor poses are interpolated linearly between the simulation steps.
  Gaps are capped at 30 m; a frame without a box in the corridor has no gap ("free"), which is a positive label for
  every output. Every actor box counts; in the validation and test frames of the report's data all labelled boxes
  are vehicles.
* **Ego speed** (`ego_speed`): the mean speed over the 0.5 s before the frame, from the true poses. A frame with a
  speed below 0.5 m/s is a *standstill frame*.

```bash
python scripts/training/detector.py build --runs runs/a runs/b --out data/detector              # one process
python scripts/training/detector.py build --runs-file runs.txt --out data/detector --shard 3/12   # one of 12
```

A run directory may hold the rollouts at any depth; the name of the run directory is part of every frame's key, so
the names must differ. The builder writes parts of 100 rollouts under `<out>/sIIIofNNN/`: `part_K.npy` (uint8
images), `part_K.jsonl` (one row per frame: `log`, `scene_id`, `run`, `rollout_id`, `frame`, `t_us`, `ego_speed`,
`gap_m`) and `part_K.meta.json`, written last. A repeated call skips finished parts; use one shard count per output
directory. A rollout that cannot be read is recorded in the meta file and skipped. One frame takes 344 kB, the data
set of the report 43 GB.

**Split by log file.** A scene id is `<nuPlan log name>-<16 hex digits>`; the data are split by the log name, so that
no log file contributes to two splits. The lists of the detector of the report are in `splits/`; `train` and
`evaluate` read them from there in a source checkout (editable install), or from the directory given with `--splits`:

| List | Log files listed | Log files with frames | Frames | Rollouts |
|---|---:|---:|---:|---:|
| `detector_train_logs.txt` | 54 | 43 | 49,250 | 4,480 |
| `detector_val_logs.txt` | 46 | 46 | 41,022 | 3,732 |
| `detector_test_logs.txt` | 47 | 47 | 33,539 | 3,049 |

Eleven log files of the training list have no rollout in the data. For the detector, *validation* and *test* refer to
its own split, not to the scene lists of the evaluation: of the 59 log files of `splits/validation.txt`, 17 are test
log files of the detector, 23 are among its validation log files and 19 are in its training list. The report gives
the result of the free-space creep separately for the held starts on the detector's test log files (Appendix D.2).

### Training

```bash
python scripts/training/detector.py train --data data/detector --out runs/detector
```

writes `best.pt` (the epoch with the lowest validation loss), `last.pt`, `train_log.jsonl` and `train_summary.json`.
`--weights` takes a local directory with the SegFormer checkpoint instead of its Hugging Face id.

| Setting | Value |
|---|---|
| epochs, batch size | 6, 128 (the last incomplete batch of an epoch is dropped) |
| optimiser | AdamW, learning rate 6e-5 for the encoder and 6e-4 for the head, weight decay 0.01 |
| schedule | linear warm-up, then cosine decay to zero; gradient-norm clip 5 |
| warm-up | 300 steps, but at most a tenth of all steps: 230 steps for the data of the report (6 x 384 steps) |
| loss | binary cross-entropy on the eight outputs, one weight per frame |
| frame weights | inverse to the frequency of the frame's gap class, capped at 30 times the smallest weight |
| augmentation | mirror (p = 0.5), zoom of +-2 %, shift of +-8 px across and +-2 px down, brightness / contrast / saturation of +-20 % |
| dropout | 0.1 before the first linear layer |
| precision | half-precision autocast on the GPU |
| seed | 0 |

The gap classes are: below 2 m, 2-3, 3-4, 4-5, 5-6, 6-8, 8-10, 10-15, and from 15 m or free. The detector of the
report is epoch 3 of 6, with a validation loss of 0.1337. Training takes about five minutes on one GPU; the images of
the training and validation frames are held in memory (31 GB).

### Evaluation

```bash
python scripts/training/detector.py evaluate --data data/detector --checkpoint runs/detector/best.pt \
    --out runs/detector/eval
python scripts/training/detector.py evaluate --scores runs/detector/eval/scores.npz    # the table again, no model
```

The first call scores the validation and test frames, writes `scores.npz` (logits and labels) and `report.json`, and
prints the rows of Table 5 of the report. For the detector of the report:

| Quantity | Value |
|---|---|
| Standstill test frames with a vehicle within 5 m, reported free | 3 of 1,334 (0.22 %) |
| Standstill test frames without a vehicle within 10 m, reported free | 709 of 863 (82 %) |
| Area under the curve of the output on standstill test frames | 0.997 |

The area under the curve is that of the logit "gap of at least 8 m" against the label "gap of at least 8 m" on the
2,970 standstill test frames. The command also prints the *validation thresholds*: the smallest threshold that
reports at most a set share of the validation frames with a vehicle within 5 m free. For the detector of the report
they are 2.82 (1 %) and 4.26 (0.5 %) over all validation frames and 3.53 (0.5 %) over the frames at 0.5-3 m/s. The
operating point 3.5 is set from these values, before any closed-loop run.

### Export

```bash
python scripts/training/detector.py export --checkpoint runs/detector/best.pt --out-dir checkpoints --data data/detector
```

writes `checkpoints/near_field_detector.ts` and `checkpoints/near_field_detector.meta.json`, the two files named in
`DetectorConfig`. The module is traced on the CPU for one frame: input uint8 `[1, 3, 256, 448]` (RGB, channel first),
output float32 `[1, 8]` ordered logits. The scale by 1/255 and the normalisation are inside the module, so the driver
hands over the uint8 crop as the data set stores it.

The meta file has the format `nfd_ts_v1`. `guardltf.detector.read_meta` reads the first eight keys:

| Key | Content |
|---|---|
| `format`, `input` | `nfd_ts_v1`, `uint8_nchw_rgb` |
| `heads_m` | the eight distances |
| `camera` | `CAM_F0` |
| `frame_wh`, `crop`, `out_wh` | `[1920, 1080]`, `[330, 360, 1590, 1080]`, `[448, 256]` |
| `ts_sha256` | sha256 of the TorchScript file; the driver refuses a meta file of another module |
| `input_shape`, `output`, `norm`, `resize` | description of the input and output, for the reader |
| `ckpt_sha256`, `ckpt_epoch`, `ckpt_val_loss`, `backbone_weights`, `ts_file`, `ts_bytes`, `export` | where the module comes from, and the results of the checks below |

The export never overwrites an existing pair of files. It fails (and writes no meta file) unless the traced module
reproduces the network within 0.001 on 16 random frames, before and after it is saved and loaded again; with
`--data` also on 256 stored frames, half of them standstill frames, where no frame may change sides at the operating
point.
