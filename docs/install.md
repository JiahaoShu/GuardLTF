# Installation

GuardLTF runs inside the environment of py123d-garage, which provides the Latent TransFuser (LTF) planner and the
AlpaSim driver service that GuardLTF extends.

## 1. py123d-garage and AlpaSim

```bash
git clone --branch v0.2.2 https://github.com/kesai-labs/py123d_garage.git
cd py123d_garage
lib/alpasim/tools/setup_alpasim.sh      # clones AlpaSim (branch e2e_challenge) and installs py123d-garage into it
```

Follow `docs/evaluation/alpasim.md` of py123d-garage for the requirements (Docker with the NVIDIA runtime, `uv`) and
for the nuPlan-track scene packages (`OpenDriveLab/AlpasimChallenge2026_nuplan_track` on Hugging Face). GuardLTF uses
py123d-garage v0.2.2 (commit `ad6cb51`), Python 3.12 and PyTorch 2.8.

## 2. GuardLTF

Install this package into the same environment:

```bash
git clone https://github.com/JiahaoShu/GuardLTF.git
uv pip install -e GuardLTF            # add ".[train]" for the training code, ".[dev]" for the tests
```

The driver itself needs only NumPy and PyYAML in addition to py123d-garage.

## 3. Weights

| File | What it is | Source |
|---|---|---|
| `checkpoints/ltf/model_0.pth`, `sensor_rig_nuplan.yaml` | public LTF checkpoint `ltf-base-joint64-68M` and its camera rig | py123d-garage (CC BY-NC-SA 4.0) |
| `checkpoints/road_boundary_decoder.pth` | the final road-boundary-aware decoder | trained with [`training.md`](training.md#road-boundary-aware-decoder) |
| `checkpoints/near_field_detector.ts`, `near_field_detector.meta.json` | the near-field detector and its description | trained with [`training.md`](training.md#near-field-detector) |

The paths of the last two rows are the defaults of [`configs/guardltf.yaml`](../configs/guardltf.yaml)
(`decoder_gate.weights`, `detector.model`, `detector.meta`); relative paths are resolved from the working directory.

## 4. Tests

```bash
pytest
```

The tests need NumPy, PyTorch and PyYAML; they do not need py123d-garage, the simulator or any weights.

## 5. Container

The challenge evaluates a container that serves the AlpaSim driver API. The GuardLTF container is the submission
image of py123d-garage with three additions: this package, the road-boundary-aware decoder and the near-field
detector.

1. Build the base image with py123d-garage v0.2.2 for the nuPlan track, with the public LTF checkpoint and the default
   driver settings of py123d-garage (no `DRIVER_OVERRIDES`; see `docs/evaluation/alpasim.md` of py123d-garage):

   ```bash
   TRACK=nuplan CHECKPOINT_FILE=<ltf>/model_0.pth scripts/alpasim_submission/build_docker_image.sh
   ```

2. Build the GuardLTF image from this repository:

   ```bash
   BASE_IMAGE=py123d-garage-ltfv6:dev WEIGHTS_DIR=checkpoints TAG=dev scripts/submission/build_image.sh
   ```

3. Test and submit the image `guardltf:<tag>` with `scripts/alpasim_submission/smoke_test_image.sh` and
   `submit_image.sh` of py123d-garage. Registration and limits (image size, GPU memory, no network access, read-only
   file system) follow the challenge's own instructions.

[`docker/submission.Dockerfile`](../docker/submission.Dockerfile) copies the package and the weights into the image
and replaces the entry point by `python -m guardltf.alpasim.evaluate`. [`docker/image.yaml`](../docker/image.yaml)
holds the weight paths inside the image; every other parameter keeps the default of `configs/guardltf.yaml`.

**Runtime.** On an H100 GPU the 95th-percentile time per replan is typically 50 to 64 ms, and 86 to 88 ms in held
starts, where the near-field detector runs. GPU memory peaks at 1.8 GiB with both decoders. One decoder runs on most
replans; the detector runs only while a car is held.
