<h1 align="center">GuardLTF</h1>

<p align="center">
Guarded Latent TransFuser with a Risk-Aware Decision Layer<br>
<b>First place, nuPlan track, AlpaSim E2E Closed Loop Challenge 2026</b>
</p>

<p align="center">
<a href="https://arxiv.org/abs/2611.40275">Technical report (arXiv)</a> |
<a href="docs/install.md">Install</a> |
<a href="docs/method.md">Method and code map</a> |
<a href="docs/evaluation.md">Evaluation</a> |
<a href="docs/training.md">Training</a> |
<a href="docs/install.md#5-container">Container</a>
</p>

<p align="center">
<img src="assets/overview.png" alt="Overview of GuardLTF" width="900">
</p>

GuardLTF is a camera-only Guarded Latent TransFuser planner with a risk-aware decision layer, developed by our team,
SymPhi, for the nuPlan track of the
[AlpaSim E2E Closed Loop Challenge 2026](https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026).
The team took first place with GuardLTF (lite), a lighter version with only the hold, the release and the road guard.
In this track a single at-fault collision or off-road exit sets the score of a scene to zero, and camera-only
perception of road boundaries is imperfect. GuardLTF keeps the public Latent TransFuser (LTF) planner of
[py123d-garage](https://github.com/kesai-labs/py123d_garage) frozen and adds two components:

- **Road-boundary-aware decoder.** A second trajectory decoder, fine-tuned from the LTF decoder with a hinge loss on
  the distance between the planned vehicle footprint and the drivable-area boundary, keeps planned trajectories
  within the drivable area. The mapped drivable area is a training label only; no map is needed at run time.
- **Risk-aware decision layer.** A fixed set of conditions around the planner. While the car moves, the decoder gate
  selects the plan of one of the two decoders and the moving-safety module stops the car behind a lead vehicle. While
  the car stands, the standstill module holds it, releases it when the lead departs and lets it creep a short
  distance on a road that the near-field detector, a small camera network, confirms to be free.

Four behaviours of the decision layer are simple checks on the planner's own outputs and need neither the second
decoder nor the detector: the hold of a standing car, its release once the lead vehicle has moved away, the stop
behind a lead vehicle or a crossing road user, and the guard that keeps the plan on the predicted road. The report
calls them the *basic safeguards*.

## Results

Closed loop in AlpaSim, one rollout per scene. LTF denotes the public checkpoint without any change; every other
configuration is a variant of GuardLTF and is named by what it contains. GuardLTF (safeguards) is the frozen LTF
planner with only the basic safeguards and no second decoder; GuardLTF (+decoder), (+lead) and (+creep) add
components to it in cumulative stages; GuardLTF is the full system. Incident scenes: scenes with an at-fault
collision or an off-road exit. Distance: km driven per incident scene.

**Validation set** (3,625 scenes of the public scene packages, [`splits/validation.txt`](splits/validation.txt)):

| Configuration | Added components | Incident scenes ↓ | At-fault collisions ↓ | Mean scene score ↑ | Distance (km) ↑ |
|---|---|---:|---:|---:|---:|
| LTF | public checkpoint, no change | 103 | 11 | 0.936 | 0.79 |
| GuardLTF (safeguards) | hold, release, lead stop, road guard | 90 | 10 | 0.924 | 0.91 |
| GuardLTF (+decoder) | preliminary decoder, gated | 57 | 7 | 0.933 | 1.45 |
| GuardLTF (+lead) | release and launch, braking cap, pace gain | 58 | 7 | 0.934 | 1.43 |
| GuardLTF (+creep) | free-space creep, launch for rolling starts | 58 | 7 | 0.953 | 1.44 |
| **GuardLTF** | final decoder | **45** | 7 | **0.957** | **1.86** |

The paired difference of the mean scene score from LTF to GuardLTF is +0.0207, with a 95 % confidence interval of
[+0.0101, +0.0281] (bootstrap over recording sessions).

**Official test set** (1,000 hidden scenes, final leaderboard of the challenge):

| Entry | Capability score ↑ | Mean scene score ↑ | Distance (km) ↑ |
|---|---:|---:|---:|
| DiffusionDrive, SimScale release (organisers) | 1147 | 0.7777 | 0.27 |
| GTRS-Dense, SimScale release (organisers) | 1080 | 0.7624 | 0.41 |
| LTF, best entry of the organisers | 2478 | 0.9437 | 0.98 |
| LTF, public checkpoint | 2444 | 0.9205 | 0.83 |
| GuardLTF (lite) | **2573** | 0.9693 | 1.77 |
| GuardLTF (safeguards) | 2548 | 0.9711 | 1.96 |
| GuardLTF (+lead) | 2552 | 0.9751 | **3.55** |
| GuardLTF | 2535 | **0.9763** | 2.28 |

The capability score is the ranking score of the leaderboard, fitted jointly over all entries; the public checkpoint
is submitted without any change, and its capability score is the median over five such entries. The distance is the
leaderboard's average distance between at-fault incidents. GuardLTF (lite) is the entry with which the team took
first place; the scores of our four entries lie within one another's 95 % intervals, which are about 300 points wide.

## Repository

```
guardltf/                 the driver: configuration, BEV reading, decoder gate, decision layer, detector
guardltf/alpasim/         the AlpaSim driver service (extends the driver of py123d-garage)
guardltf/evaluation/      metrics and paired comparisons on AlpaSim results
guardltf/training/        training of the road-boundary-aware decoder and of the near-field detector
configs/guardltf.yaml     every parameter of the decision layer, with unit and meaning
splits/                   scene lists of the validation set and of the development scenes
scripts/                  entry points for evaluation, training and the container
docker/                   container recipe
tests/                    unit tests
```

[`docs/method.md`](docs/method.md) maps every component of the report to its module.

## Getting started

1. [Install](docs/install.md) py123d-garage v0.2.2, AlpaSim and this package.
2. Train the [road-boundary-aware decoder](docs/training.md#road-boundary-aware-decoder) and the
   [near-field detector](docs/training.md#near-field-detector), and place them under `checkpoints/`
   (paths in [`configs/guardltf.yaml`](configs/guardltf.yaml)).
3. Start the driver:

   ```bash
   python -m guardltf.alpasim.evaluate \
       policy_config.evaluation_checkpoint_files=[checkpoints/ltf/model_0.pth] \
       policy_config.evaluation_sensor_rig_file=checkpoints/ltf/sensor_rig_nuplan.yaml \
       guardltf_config=configs/guardltf.yaml host=0.0.0.0 port=6789
   ```

4. Run scenes against it and read the scores ([evaluation](docs/evaluation.md)):

   ```bash
   ALPASIM_DIR=/path/to/alpasim ALPASIM_NUPLAN_ROOT=/path/to/nuplan-track-data \
       scripts/evaluation/run_closed_loop.sh splits/validation.txt runs/guardltf-validation
   python -m guardltf.evaluation.report --runs runs/guardltf-validation --scenes splits/validation.txt
   ```

The challenge container is built as described in [`docs/install.md`](docs/install.md#5-container).

## Citation

```bibtex
@misc{shu2026guardltf,
  title         = {Guarded Latent TransFuser with a Risk-Aware Decision Layer:
                   AlpaSim E2E Closed Loop Challenge Technical Report},
  author        = {Shu, Jiahao and Hong, Zhiqing and Guo, Baoshen},
  year          = {2026},
  eprint        = {2611.40275},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.40275}
}
```

Please also cite py123d-garage and AlpaSim, as described in their repositories.

## License and acknowledgements

The code is released under the [Apache License 2.0](LICENSE). The public LTF checkpoint, the SegFormer weights and
the datasets keep their own licences; see [`NOTICE`](NOTICE).

GuardLTF builds on [py123d-garage](https://github.com/kesai-labs/py123d_garage) (the LTF planner and its AlpaSim
driver), [AlpaSim](https://github.com/NVlabs/alpasim), [SegFormer](https://github.com/NVlabs/SegFormer) and the
[nuPlan](https://www.nuscenes.org/nuplan) dataset. We thank the organisers of the challenge, the NVIDIA Autonomous
Vehicle Research Group, KE:SAI and HKU OpenDriveLab.
