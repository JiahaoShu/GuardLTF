# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Training rows: their planner inputs, their storage and the composition of a batch.

A *row* is one planning instant with its labels. There are two kinds:

* frame rows: recorded nuPlan frames. The planner inputs come from the frame cache of py123d-garage, built once with
  its cache builder for the split ``nuplan_train`` at one anchor per second. A frame is identified by
  ``<log name>/<scene id>``; a frame row stores the position of its frame in the cache data set and this key, and
  every read checks the key again. The row holds the label raster of the drivable area and the margins of the
  recorded human drive.
* rollout rows: replans of closed-loop rollouts of our own system. A rollout of AlpaSim leaves a log
  (``rollout.asl``) with every message the driver received; replaying these messages in log order through the driver
  service of py123d-garage reproduces, at every replan, the backbone features that the planning decoder saw. They are
  the planner inputs of the row, which additionally holds the road-user boxes along the plan and the failure of its
  rollout.

Files:

    <features>/<run>/<rollout>.npz  time_us (T,), bev (T, ...), registers (T, ...) as float16, speed (T,),
                                    target_points (T, ...), served_plan (T, 64, 3) in the ego frame of the replan
    rows_NNN.npz                    key, log, speed, pose (x, y, z, yaw), human_margin (N, 64), on_road,
                                    dataset_index; rollout rows also scene, rollout, time_us, failure,
                                    failure_time_us, near_failure, road_user_boxes (N, 64, J, 5),
                                    road_user_mask (N, 64), road_user_margin (N, 64)
    rows_NNN_raster.npy             (N, 240, 480) int8 signed-distance rasters, memory-mapped by the reader
    reference_NNN.npz               key and the output of the frozen public decoder on the row: end_state (N, S),
                                    plan_actions and plan_on_path (N, 64, 3), their margins (N, 64), a finite flag

Written against py123d-garage v0.2.2 and the gRPC messages of AlpaSim; all imports of these packages are local to
the functions.
"""

from __future__ import annotations

import bisect
import dataclasses
import glob
import hashlib
import math
import os
import re
import struct
import uuid
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from guardltf.training.decoder.boundary import (
    ACTIVE_BAND_M,
    MOVING_SPEED_MPS,
    PLAN_STEPS,
    SERVED_SWITCH_MPS,
    STEPS_3S,
    STEPS_4S,
    WINDOW,
    min_over_steps,
)
from guardltf.training.decoder.road_users import STEP_US

if TYPE_CHECKING:
    from guardltf.training.decoder.train import BatchConfig

_ENV_REFERENCE = re.compile(r"\$\{oc\.env:([A-Za-z_][A-Za-z0-9_]*)\}")

REPLAN_US = 500_000  # replan period of the driver
DRIVER_MESSAGES = ("driver_camera_image", "driver_ego_trajectory", "route_request", "driver_request")

ROW_FIELDS = ("key", "log", "speed", "pose", "human_margin", "on_road", "dataset_index")
ROLLOUT_FIELDS = (
    "scene",
    "rollout",
    "time_us",
    "failure",
    "failure_time_us",
    "near_failure",
    "road_user_boxes",
    "road_user_mask",
    "road_user_margin",
)
REFERENCE_FIELDS = ("end_state", "plan_actions", "plan_on_path", "margin_actions", "margin_on_path", "finite")


def _resolve_env(value: Any) -> Any:
    """Resolve ``${oc.env:NAME}`` references of a preset path, as the Hydra entry point of the package would."""
    if not isinstance(value, str) or "${" not in value:
        return value
    return _ENV_REFERENCE.sub(lambda match: os.environ[match.group(1)], value)


def frame_source(cache_store: str, stride_s: float = 1.0) -> Any:
    """Data source of the training frames: split ``nuplan_train`` with the filters of the public training recipe.

    Args:
        cache_store: Name of the cache store under ``$PY123D_GARAGE_DATA_ROOT/nuplan/py123d_garage_cache``.
        stride_s: Time between two anchors of a log in seconds.

    Returns:
        The offline data source configuration with resolved root directories.
    """
    from py123d_garage.config.presets.offline_data_sources.nuplan import _PLAUSIBILITY_FILTER_FNS, _nuplan
    from py123d_garage.config.presets.training import latent_transfuser as presets

    architecture = presets._source_architecture()
    source = _nuplan(architecture, "nuplan_train", cache_store, list(_PLAUSIBILITY_FILTER_FNS), stride_s)
    roots = {name: _resolve_env(getattr(source, name, None)) for name in ("data_root", "cache_root")}
    return dataclasses.replace(source, **{name: root for name, root in roots.items() if root is not None})


def open_frame_cache(policy_config: Any, cache_store: str, work_dir: str, workers: int, stride_s: float = 1.0) -> Any:
    """Open the cached training frames as a torch data set.

    The samples are built by the data pipeline of the public post-training recipe with a trainable backbone, so
    that every sample carries the camera canvas rather than cached backbone features.

    Args:
        policy_config: Policy configuration of the evaluated planner (``policy.policy_config`` of the config).
        cache_store: Name of the cache store.
        work_dir: Directory for the files the data pipeline writes.
        workers: Worker processes of the start-up scan.
        stride_s: Time between two anchors of a log in seconds.

    Returns:
        A ``torch.utils.data.ConcatDataset`` over the frames.
    """
    import torch
    from py123d_garage.api.abstract_policy import AbstractPolicy
    from py123d_garage.common.config_help import build_from_string
    from py123d_garage.config.presets.training import latent_transfuser as presets
    from py123d_garage.training import train as host_train

    config = presets._posttrain([frame_source(cache_store, stride_s)])
    transfuser = config.policy_config.transfuser_config
    backbone = dataclasses.replace(transfuser.backbone_config, freeze_backbone=False)
    transfuser = dataclasses.replace(transfuser, backbone_config=backbone)
    config = dataclasses.replace(
        config,
        policy_config=dataclasses.replace(config.policy_config, transfuser_config=transfuser),
        num_seeds=1,
        startup_num_workers=workers,
        cache_mirror_root=None,
        session_cache=False,
    )
    os.makedirs(work_dir, exist_ok=True)
    data_policy = build_from_string(policy_config, AbstractPolicy)
    ranks = host_train.Ranks(0, 1, 0, 1)
    datasets = host_train.build_source_datasets(config, data_policy, Path(work_dir), None, None, ranks)
    return torch.utils.data.ConcatDataset(datasets)


def locate(cache: Any, index: int) -> tuple[Any, int]:
    """Member data set and local index of a position in the frame cache.

    Args:
        cache: The data set returned by ``open_frame_cache``.
        index: Position in the concatenated data set.

    Returns:
        The member data set and the index inside it.
    """
    member = bisect.bisect_right(cache.cumulative_sizes, int(index))
    before = int(cache.cumulative_sizes[member - 1]) if member else 0
    return cache.datasets[member], int(index) - before


def frame_key(dataset: Any, index: int) -> tuple[str, str]:
    """Log name and scene id of a cached frame, without loading the sample.

    Args:
        dataset: A member data set of the frame cache.
        index: Index inside it.

    Returns:
        The log name and the scene id.
    """
    packed = getattr(dataset, "scene_uuids", None)
    names = getattr(dataset, "_scene_log_names", None)
    if packed is not None and names is not None:
        log_names, log_index = names
        return str(log_names[log_index[index]]), str(uuid.UUID(bytes=bytes(np.asarray(packed[index], np.uint8))))
    scene = dataset.scenes[index]
    return str(scene.log_name), str(scene.scene_uuid)


def frame_rows_dataset(cache: Any, dataset_index: np.ndarray, keys: Sequence[str]) -> Any:
    """Planner inputs of frame rows.

    Args:
        cache: The data set returned by ``open_frame_cache``.
        dataset_index: Position of every row's frame in the cache, (N,).
        keys: Row keys ``<log>/<scene id>``, (N,).

    Returns:
        A torch data set whose item ``j`` is ``{"row": j, "camera": uint8 canvas, "speed": (1,), "target_points"}``.
    """
    import torch

    positions = np.asarray(dataset_index, np.int64)
    keys = [str(k) for k in keys]

    class FrameRows(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(positions)

        def __getitem__(self, j: int) -> dict[str, Any]:
            member, local = locate(cache, positions[j])
            log, scene = frame_key(member, local)
            if f"{log}/{scene}" != keys[j]:
                raise RuntimeError(f"frame cache position {positions[j]} holds {log}/{scene}, not {keys[j]}")
            sample = member[local]
            return {
                "row": int(j),
                "camera": sample.features.camera_feature,
                "speed": sample.features.velocity.reshape(-1)[:1].float(),
                "target_points": sample.navigation.target_points.float(),
            }

    return FrameRows()


def find_rollouts(run_dir: str) -> list[dict[str, str]]:
    """Finished rollouts of an AlpaSim run directory.

    Args:
        run_dir: Directory with ``part*/rollouts/<scene>/<rollout>/`` and ``part*/eval-config.yaml``.

    Returns:
        One mapping per rollout with ``run``, ``scene``, ``rollout``, ``log_file``, ``metrics``, ``eval_config`` and
        ``user_config``.
    """
    run = os.path.basename(os.path.normpath(run_dir))
    out = []
    for part in sorted(glob.glob(os.path.join(run_dir, "part*"))):
        if not os.path.exists(os.path.join(part, "eval-config.yaml")):
            continue
        for log_file in sorted(glob.glob(os.path.join(part, "rollouts", "*", "*", "*.asl"))):
            folder = os.path.dirname(log_file)
            if not os.path.exists(os.path.join(folder, "_complete")):
                continue
            out.append(
                {
                    "run": run,
                    "scene": os.path.basename(os.path.dirname(folder)),
                    "rollout": os.path.basename(folder),
                    "log_file": log_file,
                    "metrics": os.path.join(folder, "metrics.parquet"),
                    "eval_config": os.path.join(part, "eval-config.yaml"),
                    "user_config": os.path.join(part, "generated-user-config-0.yaml"),
                }
            )
    return out


def read_log(path: str) -> Iterator[Any]:
    """Messages of a rollout log.

    Args:
        path: ``rollout.asl``, a sequence of length-prefixed ``LogEntry`` messages.

    Returns:
        The decoded messages in log order; a truncated last message is dropped.
    """
    from alpasim_grpc.v0.logging_pb2 import LogEntry

    with open(path, "rb") as f:
        while True:
            head = f.read(4)
            if len(head) < 4:
                return
            (size,) = struct.unpack(">L", head)
            body = f.read(size)
            if len(body) != size:
                return
            yield LogEntry.FromString(body)


def _yaw(quaternion: Any) -> float:
    """Yaw of a quaternion message."""
    q = quaternion
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def plan_in_ego_frame(served: np.ndarray, time_us: int, ego: Sequence[float]) -> np.ndarray | None:
    """Convert a served trajectory into plan poses in the ego frame of its replan.

    A replan serves a trajectory whose first pose is the ego pose of the request; a request between two replans
    serves a slice of the previous plan, which does not start there.

    Args:
        served: Rows (time_us, x, y, yaw) of the served trajectory in the local frame of the scene.
        time_us: Time of the drive request.
        ego: Ego pose (x, y, yaw) of the request in the local frame.

    Returns:
        Poses (64, 3) at 0.1 s steps after the request, NaN after the end of the served trajectory; None when the
        trajectory is not that of a replan.
    """
    s = np.asarray(served, dtype=np.float64)
    if s.ndim != 2 or len(s) < 2 or int(round(s[0, 0])) != int(time_us):
        return None
    turn = (s[0, 3] - ego[2] + math.pi) % (2.0 * math.pi) - math.pi
    if math.hypot(s[0, 1] - ego[0], s[0, 2] - ego[1]) > 1e-4 or abs(turn) > 1e-5:
        return None
    cos, sin = math.cos(s[0, 3]), math.sin(s[0, 3])
    d = s[:, 1:3] - s[0, 1:3]
    xy = np.stack([cos * d[:, 0] + sin * d[:, 1], -sin * d[:, 0] + cos * d[:, 1]], axis=-1)
    yaw = (np.unwrap(s[:, 3]) - s[0, 3] + np.pi) % (2.0 * np.pi) - np.pi
    elapsed = np.round(s[:, 0] - time_us).astype(np.int64)
    out = np.full((PLAN_STEPS, 3), np.nan)
    for k in range(PLAN_STEPS):
        match = np.nonzero(elapsed == STEP_US * (k + 1))[0]
        if len(match):
            out[k] = (xy[match[0], 0], xy[match[0], 1], yaw[match[0]])
    return out


def served_plans(entries: Sequence[Any]) -> dict[int, np.ndarray]:
    """Plans that the system served at the replans of a rollout.

    Args:
        entries: The messages of the rollout log.

    Returns:
        Mapping from the time of a replan in microseconds to its plan (64, 3) in the ego frame of the replan.
    """
    requests: list[dict[str, Any]] = []
    ego: tuple[float, float, float] | None = None
    for entry in entries:
        kind = entry.WhichOneof("log_entry")
        if kind == "driver_ego_trajectory" and len(entry.driver_ego_trajectory.trajectory.poses):
            pose = entry.driver_ego_trajectory.trajectory.poses[-1].pose
            ego = (float(pose.vec.x), float(pose.vec.y), _yaw(pose.quat))
        elif kind == "driver_request":
            requests.append({"time_us": int(entry.driver_request.time_now_us), "ego": ego, "served": None})
        elif kind == "driver_return" and requests and requests[-1]["served"] is None:
            requests[-1]["served"] = [
                (float(p.timestamp_us), float(p.pose.vec.x), float(p.pose.vec.y), _yaw(p.pose.quat))
                for p in entry.driver_return.trajectory.poses
            ]
    plans: dict[int, np.ndarray] = {}
    last_replan: int | None = None
    for request in requests:
        replan = last_replan is None or request["time_us"] - last_replan >= REPLAN_US - 1_000
        if request["served"] and request["ego"] is not None:
            plan = plan_in_ego_frame(np.asarray(request["served"]), request["time_us"], request["ego"])
            replan = replan and plan is not None and bool(np.isfinite(plan).all(1).any())
            if replan:
                plans[request["time_us"]] = plan
        if replan:
            last_replan = request["time_us"]
    return plans


def _open_driver(checkpoint: str, sensor_rig: str, work_dir: str) -> tuple[Any, dict[str, Any]]:
    """Driver service of py123d-garage with hooks that capture the planner inputs of every forward pass."""
    from py123d_garage.common.config_help import load_evaluation_config
    from py123d_garage.config.schema.evaluation.alpasim_config import AlpasimBenchmarkConfig
    from py123d_garage.evaluation.alpasim.help import driver_service

    overrides = [
        f"hydra.run.dir={work_dir}",
        f"policy_config.evaluation_checkpoint_files=[{checkpoint}]",
        f"policy_config.evaluation_sensor_rig_file={sensor_rig}",
    ]
    driver = driver_service.GarageDriver(load_evaluation_config(AlpasimBenchmarkConfig, "evaluate_alpasim", overrides))
    driver._policy_thread.join()
    if driver._policy_error is not None:
        raise driver._policy_error
    policy = driver._py123d_garage_policy
    captured: dict[str, Any] = {}
    forward = policy.forward

    def keep_backbone(_module: Any, _inputs: Any, output: Any) -> None:
        captured["bev"], _, captured["registers"] = output

    def keep_inputs(features: Any, navigation: Any) -> Any:
        captured["inputs"] = (features, navigation)
        return forward(features, navigation)

    policy.backbone.register_forward_hook(keep_backbone)
    policy.forward = keep_inputs
    return driver, captured


class _Context:
    """Stand-in for the gRPC context; the driver only calls ``abort`` on errors."""

    def abort(self, code: Any, details: str) -> None:
        raise RuntimeError(f"driver abort {code}: {details}")


def replay_rollout(driver: Any, captured: dict[str, Any], entries: Sequence[Any]) -> list[dict[str, Any]]:
    """Feed the logged driver messages of one rollout through the driver service.

    Args:
        driver: The driver service from ``_open_driver``.
        captured: The capture dictionary that belongs to it.
        entries: The messages of the rollout log.

    Returns:
        One mapping per drive request at which the planner ran: ``time_us``, ``bev``, ``registers`` (float16),
        ``speed`` and ``target_points``.
    """
    from alpasim_grpc.v0 import egodriver_pb2

    context, rows, session, started = _Context(), [], None, False
    try:
        for entry in entries:
            kind = entry.WhichOneof("log_entry")
            if kind == "rollout_metadata":
                session = str(entry.rollout_metadata.session_metadata.session_uuid)
            elif kind == "driver_session_request":
                driver.start_session(entry.driver_session_request, context)
                session, started = str(entry.driver_session_request.session_uuid), True
            elif kind in DRIVER_MESSAGES and not started:
                # A log without a session request: announce the driver's cameras with the calibration of the rig.
                request = egodriver_pb2.DriveSessionRequest(session_uuid=session)
                for camera in sorted(driver._camera_id_by_alpasim_id):
                    request.rollout_spec.vehicle.available_cameras.add(logical_id=camera)
                driver.start_session(request, context)
                started = True
            if kind == "driver_camera_image":
                driver.submit_image_observation(entry.driver_camera_image, context)
            elif kind == "driver_ego_trajectory":
                driver.submit_egomotion_observation(entry.driver_ego_trajectory, context)
            elif kind == "route_request":
                driver.submit_route(entry.route_request, context)
            elif kind == "driver_request":
                captured.pop("inputs", None)
                driver.drive(entry.driver_request, context)
                if "inputs" in captured:
                    features, navigation = captured.pop("inputs")
                    rows.append(
                        {
                            "time_us": int(entry.driver_request.time_now_us),
                            "bev": captured["bev"][0].half().cpu().numpy(),
                            "registers": captured["registers"][0].half().cpu().numpy(),
                            "speed": float(features.velocity.reshape(-1)[0]),
                            "target_points": navigation.target_points[0].float().cpu().numpy(),
                        }
                    )
    finally:
        if started:
            driver.close_session(egodriver_pb2.DriveSessionCloseRequest(session_uuid=session), context)
    return rows


def record_features(
    run_dirs: Sequence[str], out_dir: str, checkpoint: str, sensor_rig: str, scenes: Sequence[str] | None = None
) -> None:
    """Record the planner inputs and the served plans of all finished rollouts of AlpaSim runs.

    Args:
        run_dirs: Run directories of the rollout collection.
        out_dir: Feature directory; one file ``<run>/<rollout>.npz`` per rollout, existing files are kept.
        checkpoint: Checkpoint of the public planner.
        sensor_rig: Sensor-rig file of the evaluation.
        scenes: Scene ids to keep; all scenes when None.
    """
    driver, captured = _open_driver(checkpoint, sensor_rig, os.path.join(out_dir, "_hydra"))
    wanted = None if scenes is None else set(scenes)
    for rollout in (r for run in run_dirs for r in find_rollouts(run)):
        path = os.path.join(out_dir, rollout["run"], rollout["rollout"] + ".npz")
        if os.path.isfile(path) or (wanted is not None and rollout["scene"] not in wanted):
            continue
        entries = list(read_log(rollout["log_file"]))
        try:
            rows = replay_rollout(driver, captured, entries)
        except Exception as error:  # noqa: BLE001  (one unreadable rollout must not end the job)
            print(f"skipped {rollout['run']}/{rollout['rollout']}: {type(error).__name__}: {error}", flush=True)
            continue
        if not rows:
            print(f"no forward pass in {rollout['run']}/{rollout['rollout']}", flush=True)
            continue
        save_features(path, rows, served_plans(entries))


def save_features(path: str, rows: Sequence[Mapping[str, Any]], plans: Mapping[int, np.ndarray]) -> None:
    """Write the feature file of one rollout.

    Args:
        path: Output file.
        rows: Replan rows from ``replay_rollout``.
        plans: Served plans by replan time from ``served_plans``.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    missing = np.full((PLAN_STEPS, 3), np.nan)
    np.savez_compressed(
        path,
        time_us=np.asarray([row["time_us"] for row in rows], np.int64),
        bev=np.stack([row["bev"] for row in rows]),
        registers=np.stack([row["registers"] for row in rows]),
        speed=np.asarray([row["speed"] for row in rows], np.float32),
        target_points=np.stack([row["target_points"] for row in rows]).astype(np.float32),
        served_plan=np.stack([plans.get(row["time_us"], missing) for row in rows]),
    )


def load_rollout_features(directory: str, keys: Sequence[str]) -> dict[str, Any]:
    """Recorded planner inputs of rollout rows.

    Args:
        directory: Feature directory with one file ``<run>/<rollout>.npz`` per rollout holding ``time_us`` (T,),
            ``bev`` (T, ...), ``registers`` (T, ...), ``speed`` (T,) and ``target_points`` (T, ...).
        keys: Row keys ``<run>/<rollout>/<time_us>``.

    Returns:
        float32 CPU tensors ``bev``, ``registers``, ``speed`` (N, 1) and ``target_points`` in the order of ``keys``.
    """
    import torch

    by_file: dict[str, list[tuple[int, int]]] = {}
    for j, key in enumerate(keys):
        run, rollout, time_us = str(key).split("/")
        by_file.setdefault(f"{run}/{rollout}", []).append((j, int(time_us)))
    out: dict[str, Any] = {}
    for name, rows in by_file.items():
        with np.load(os.path.join(directory, name + ".npz"), allow_pickle=False) as feat:
            at = {int(t): i for i, t in enumerate(np.asarray(feat["time_us"], np.int64))}
            index = [at[t] for _, t in rows]
            target = [j for j, _ in rows]
            for field in ("bev", "registers", "speed", "target_points"):
                values = torch.from_numpy(np.ascontiguousarray(np.asarray(feat[field])[index])).float()
                if field not in out:
                    out[field] = torch.zeros((len(keys),) + tuple(values.shape[1:]), dtype=torch.float32)
                out[field][target] = values
    out["speed"] = out["speed"].reshape(-1, 1)
    return out


def _save_npz(path: str, **arrays: Any) -> None:
    """Write an npz file through a temporary file, so that an interrupted job leaves no partial shard."""
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def write_rows(directory: str, shard: int, fields: Mapping[str, Any], rasters: np.ndarray) -> None:
    """Write one shard of rows.

    Args:
        directory: Row directory.
        shard: Shard number.
        fields: Arrays of ``ROW_FIELDS`` and, for rollout rows, of ``ROLLOUT_FIELDS``, each of length N.
        rasters: int8 rasters (N, height, width).
    """
    os.makedirs(directory, exist_ok=True)
    names = ROW_FIELDS + tuple(f for f in ROLLOUT_FIELDS if f in fields)
    missing = [f for f in ROW_FIELDS if f not in fields]
    if missing or any(len(fields[f]) != len(rasters) for f in names):
        raise ValueError(f"row shard {shard}: missing fields {missing} or fields of the wrong length")
    raster_path = os.path.join(directory, f"rows_{shard:03d}_raster.npy")
    np.save(raster_path + ".tmp.npy", np.ascontiguousarray(rasters, np.int8))
    os.replace(raster_path + ".tmp.npy", raster_path)
    _save_npz(os.path.join(directory, f"rows_{shard:03d}.npz"), **{f: np.asarray(fields[f]) for f in names})


def reference_path(rows_path: str) -> str:
    """File of the public decoder's output that belongs to a row shard.

    Args:
        rows_path: Path of a ``rows_NNN.npz`` file.

    Returns:
        Path of the ``reference_NNN.npz`` file in the same directory.
    """
    name = os.path.basename(rows_path).replace("rows_", "reference_")
    return os.path.join(os.path.dirname(rows_path), name)


def write_reference(rows_path: str, key: np.ndarray, fields: Mapping[str, np.ndarray]) -> None:
    """Write the public decoder's output for one shard of rows.

    Args:
        rows_path: Path of the row shard.
        key: Row keys of the shard, in row order.
        fields: Arrays of ``REFERENCE_FIELDS``.
    """
    _save_npz(reference_path(rows_path), key=key, **{f: fields[f] for f in REFERENCE_FIELDS})


class RowStore:
    """Rows of one directory: small fields in memory, rasters memory-mapped, reference output when present.

    Args:
        directory: Row directory written by ``write_rows`` and ``write_reference``.
    """

    def __init__(self, directory: str) -> None:
        self.directory = directory
        self.paths = sorted(glob.glob(os.path.join(directory, "rows_[0-9][0-9][0-9].npz")))
        if not self.paths:
            raise FileNotFoundError(f"{directory}: no row shard")
        columns: dict[str, list[np.ndarray]] = {}
        self._rasters: list[np.ndarray] = []
        shard_of, local = [], []
        for number, path in enumerate(self.paths):
            with np.load(path, allow_pickle=False) as shard:
                for name in shard.files:
                    columns.setdefault(name, []).append(np.asarray(shard[name]))
                count = len(shard["key"])
            raster = np.load(path[:-4] + "_raster.npy", mmap_mode="r")
            if len(raster) != count:
                raise ValueError(f"{path}: {count} rows but {len(raster)} rasters")
            self._rasters.append(raster)
            shard_of.append(np.full(count, number, np.int32))
            local.append(np.arange(count, dtype=np.int64))
        self.fields = {name: np.concatenate(parts) for name, parts in columns.items() if len(parts) == len(self.paths)}
        self.shard_of, self._local = np.concatenate(shard_of), np.concatenate(local)
        self.key = self.fields["key"].astype(str)
        self.n = len(self.key)
        if len(set(self.key.tolist())) != self.n:
            raise ValueError(f"{directory}: duplicate row keys")
        self.reference = self._load_reference()

    def _load_reference(self) -> dict[str, np.ndarray] | None:
        """Reference output of all shards, or None while a shard has none."""
        paths = [reference_path(p) for p in self.paths]
        if not all(os.path.isfile(p) for p in paths):
            return None
        columns: dict[str, list[np.ndarray]] = {}
        for path in paths:
            with np.load(path, allow_pickle=False) as shard:
                for name in ("key",) + REFERENCE_FIELDS:
                    columns.setdefault(name, []).append(np.asarray(shard[name]))
        out = {name: np.concatenate(parts) for name, parts in columns.items()}
        if not np.array_equal(out.pop("key").astype(str), self.key):
            raise ValueError(f"{self.directory}: the reference files do not follow the row order")
        return out

    def rasters(self, rows: Sequence[int]) -> np.ndarray:
        """Label rasters of rows.

        Args:
            rows: Row numbers.

        Returns:
            int8 array (len(rows), height, width).
        """
        rows = np.asarray(rows, np.int64)
        if not len(rows):
            return np.zeros((0, WINDOW.height, WINDOW.width), np.int8)
        return np.stack([np.asarray(self._rasters[self.shard_of[i]][self._local[i]]) for i in rows])

    def served_margin(self) -> np.ndarray:
        """Margins (N, 64) of the public decoder's served plan on the row's raster."""
        ref = self.reference
        if ref is None:
            raise ValueError(f"{self.directory}: no reference output")
        fast = np.asarray(self.fields["speed"], np.float64).reshape(-1, 1) >= SERVED_SWITCH_MPS
        return np.where(fast, ref["margin_on_path"], ref["margin_actions"])

    def usable(self) -> np.ndarray:
        """Rows that may be trained: finite reference output and the ego vehicle on the drivable area."""
        if self.reference is None:
            raise ValueError(f"{self.directory}: no reference output")
        return np.asarray(self.reference["finite"], bool) & np.asarray(self.fields["on_road"], bool)


def hinge_allowed(speed: np.ndarray, human_margin: np.ndarray) -> np.ndarray:
    """Rows on which the boundary hinge may act.

    The hinge is off below the moving speed and on rows where the recorded human drive itself leaves the mapped
    drivable area within 3 s (a map artefact or a legitimate driveway entry).

    Args:
        speed: Ego speed per row in m/s, (N,).
        human_margin: Margins of the recorded human drive, (N, 64), NaN outside the raster window.

    Returns:
        Boolean array (N,).
    """
    lowest = min_over_steps(human_margin, STEPS_3S)
    speed = np.asarray(speed, np.float64).reshape(-1)
    with np.errstate(invalid="ignore"):
        return (speed >= MOVING_SPEED_MPS) & ~(lowest < 0)


def hinge_active(served_margin: np.ndarray, speed: np.ndarray, human_margin: np.ndarray, margin_m: float) -> np.ndarray:
    """Rows on which the public decoder's served plan comes close to the boundary.

    Args:
        served_margin: Margins of the public decoder's served plan, (N, 64).
        speed: Ego speed per row in m/s, (N,).
        human_margin: Margins of the recorded human drive, (N, 64).
        margin_m: Margin m of the boundary hinge.

    Returns:
        Boolean array (N,): hinge allowed and the smallest margin within 4 s below ``margin_m + ACTIVE_BAND_M``.
    """
    with np.errstate(invalid="ignore"):
        return hinge_allowed(speed, human_margin) & (min_over_steps(served_margin, STEPS_4S) < margin_m + ACTIVE_BAND_M)


class FrameBatchSampler:
    """Row numbers of the frame part of every batch.

    Each batch is ``random_frames`` draws from the usable frames followed by ``active_frames`` draws from the
    hinge-active frames, both with replacement and with equal probability.

    Args:
        usable: Row numbers of the usable frames.
        active: Row numbers of the hinge-active frames.
        batch: Batch composition.
        batches: Number of batches.
        seed: Seed of the generator.
    """

    def __init__(self, usable: np.ndarray, active: np.ndarray, batch: BatchConfig, batches: int, seed: int) -> None:
        groups = ((usable, batch.random_frames), (active, batch.active_frames))
        self.groups = [(np.asarray(ids, np.int64), int(count)) for ids, count in groups if int(count) > 0]
        if any(not len(ids) for ids, _ in self.groups):
            raise ValueError("a batch group has no row to draw from")
        self.batches, self.seed = batches, seed

    def __len__(self) -> int:
        return self.batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed)
        for _ in range(self.batches):
            # Equal probabilities are passed explicitly: numpy then draws through the same code path as the
            # runs that produced the published decoders, and a given seed gives the same rows.
            parts = [rng.choice(ids, size=n, replace=True, p=np.ones(len(ids)) / len(ids)) for ids, n in self.groups]
            yield np.concatenate(parts).tolist()


def draw_rollout_rows(rng: np.random.Generator, near: np.ndarray, usable: np.ndarray, batch: BatchConfig) -> np.ndarray:
    """Rollout rows of one batch.

    Args:
        rng: Generator of the rollout draws.
        near: Row numbers of the usable replans shortly before a failure.
        usable: Row numbers of all usable rollout rows.
        batch: Batch composition.

    Returns:
        ``batch.rollout_rows`` row numbers: first the draws from ``near``, then the draws from ``usable``.
    """
    near_count = int(min(batch.near_failure_rows, batch.rollout_rows)) if len(near) else 0
    parts = []
    if near_count:
        parts.append(rng.choice(np.asarray(near, np.int64), size=near_count, replace=True))
    if batch.rollout_rows - near_count:
        parts.append(rng.choice(np.asarray(usable, np.int64), size=int(batch.rollout_rows - near_count), replace=True))
    return np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, np.int64)


def choose_withheld_scenes(scene: np.ndarray, failure: np.ndarray, fraction: float, seed: int) -> list[str]:
    """Scenes whose rollout rows are kept out of training.

    Among the scenes with at least one failed rollout, a seeded pseudo-random share is withheld; all rollouts of a
    withheld scene are withheld, the failed and the clean ones.

    Args:
        scene: Scene of every rollout row, (N,).
        failure: Failure kind of every rollout row, (N,); 0 means no failure.
        fraction: Share of the scenes with a failure to withhold.
        seed: Seed of the choice.

    Returns:
        Sorted names of the withheld scenes.
    """
    scene = np.asarray(scene).astype(str)
    failed = sorted(set(scene[np.asarray(failure, np.int64) > 0].tolist()))
    ordered = sorted(failed, key=lambda name: hashlib.sha256(f"{seed}|withheld|{name}".encode()).hexdigest())
    count = int(math.floor(float(fraction) * len(ordered) + 0.5)) if fraction > 0 else 0
    return sorted(ordered[:count])
