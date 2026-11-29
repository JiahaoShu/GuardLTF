# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Building the training rows: label rasters of the drivable area for nuPlan frames and for rollout replans.

The drivable area is the one the off-road metric of AlpaSim uses: the union of the lane polygons and of the road
areas, built with the functions of the simulator's own scorer. The steps run in two environments:

* ``index_frames`` reads the frame cache and needs py123d-garage;
* ``build_frame_rows`` and ``build_rollout_rows`` need the AlpaSim packages (``eval``, ``trajdata``,
  ``alpasim_runtime``, ``alpasim_utils``) and shapely, as installed in the AlpaSim base image.

All imports of these packages are local to the functions and classes that use them.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from guardltf.training.decoder import road_users
from guardltf.training.decoder.boundary import (
    PLAN_STEPS,
    WINDOW,
    on_road_at_start,
    plan_margins,
    raster_label,
    window_corners_world,
)
from guardltf.training.decoder.data import find_rollouts, frame_key, locate, write_rows

MAP_OF_LOCATION = {
    "us-ma-boston": "boston",
    "us-pa-pittsburgh-hazelwood": "pittsburgh",
    "us-nv-las-vegas-strip": "las_vegas",
    "sg-one-north": "singapore",
}
MAP_PARAMS = {  # the vector-map settings of the challenge configuration of AlpaSim
    "incl_road_lanes": True,
    "incl_road_areas": True,
    "incl_road_edges": True,
    "incl_traffic_signs": True,
    "incl_wait_lines": True,
    "collate": False,
    "keep_in_memory": True,
}
REGION_PAD_M = 100.0  # the drivable area of a log is built for the bounding box of its poses plus this pad
ELEVATION_GATE_M = 3.0  # on a map with elevation, lanes farther than this from the ego height are dropped
LANE_WIDTH_FALLBACK_M = 3.7  # width the scorer gives a lane without edges
_WORKER: dict[str, Any] = {}  # state of the pool workers, set before the fork


def _location(scene: Any) -> str:
    """Map location of a scene; the attribute differs between versions of py123d."""
    for path in ("log_metadata.location", "log_metadata.map_name", "map_metadata.location", "location"):
        value = scene
        try:
            for name in path.split("."):
                value = getattr(value, name)
        except AttributeError:
            continue
        if value:
            return str(value)
    return ""


def _anchor_pose(scene: Any) -> list[float]:
    """World pose x, y, z, yaw of the rear axle at the frame."""
    ego = scene.get_ego_state_se3_at_iteration(0)
    axle = np.asarray(ego.rear_axle_se2.array, dtype=np.float64)[:3]
    axle_3d = ego.rear_axle_3d
    height = float(np.asarray(axle_3d.array, dtype=np.float64)[2]) if hasattr(axle_3d, "array") else float(axle_3d.z)
    return [float(axle[0]), float(axle[1]), height, float(axle[2])]


def index_frames(cache: Any, out_path: str, workers: int = 12, forbidden_logs: Sequence[str] = ()) -> None:
    """List the frames of the frame cache with what the label build needs.

    Args:
        cache: The data set returned by ``data.open_frame_cache``.
        out_path: Output ``.npz`` with ``key``, ``log``, ``location``, ``pose`` (world x, y, z, yaw of the rear
            axle), ``speed``, ``human`` (the recorded future, (N, 64, 3) in the ego frame) and ``dataset_index``.
        workers: Loader processes.
        forbidden_logs: Logs that must not occur in the training frames, e.g. the logs of the evaluation scenes.
    """
    import torch

    class Frames(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(cache)

        def __getitem__(self, index: int) -> dict[str, Any]:
            member, local = locate(cache, index)
            log, scene_id = frame_key(member, local)
            sample = member[local]
            return {
                "key": f"{log}/{scene_id}",
                "log": log,
                "location": _location(sample.scene_apis[0]),
                "pose": _anchor_pose(sample.scene_apis[0]),
                "speed": float(sample.features.velocity.reshape(-1)[0]),
                "human": sample.labels.trajectory.reshape(-1, 3)[:PLAN_STEPS].float().numpy(),
            }

    loader = torch.utils.data.DataLoader(Frames(), batch_size=None, num_workers=workers, collate_fn=lambda item: item)
    items = list(loader)
    used = {item["log"] for item in items} & set(forbidden_logs)
    unknown = {item["location"] for item in items} - set(MAP_OF_LOCATION)
    if used or unknown:
        raise ValueError(f"frames from forbidden logs {sorted(used)[:3]} or of unknown map locations {sorted(unknown)}")
    np.savez(
        out_path,
        key=np.asarray([item["key"] for item in items]),
        log=np.asarray([item["log"] for item in items]),
        location=np.asarray([item["location"] for item in items]),
        pose=np.asarray([item["pose"] for item in items], np.float64),
        speed=np.asarray([item["speed"] for item in items], np.float32),
        human=np.stack([item["human"] for item in items]).astype(np.float32),
        dataset_index=np.arange(len(items), dtype=np.int64),
    )


def _polygon_parts(geometry: Any) -> list[Any]:
    """Polygons of a shapely geometry of any kind."""
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [part for member in geometry.geoms for part in _polygon_parts(member)]
    return []


def _rings(polygon: Any) -> list[np.ndarray]:
    """Exterior and interior rings of a shapely polygon."""
    exterior = np.asarray(polygon.exterior.coords, dtype=np.float64)[:, :2]
    return [exterior] + [np.asarray(hole.coords, dtype=np.float64)[:, :2] for hole in polygon.interiors]


def _overlaps(box: np.ndarray, region: np.ndarray) -> bool:
    """True when two boxes (xmin, ymin, xmax, ymax) meet."""
    return bool(box[0] <= region[2] and box[2] >= region[0] and box[1] <= region[3] and box[3] >= region[1])


class DrivableArea:
    """Drivable area of the nuPlan maps as the off-road metric of AlpaSim sees it.

    Args:
        map_cache: Root of the trajdata map cache, ``<map_cache>/<map_env>/maps/<city>.pb``.
        map_env: Name of the trajdata environment of the maps.
    """

    def __init__(self, map_cache: str = "", map_env: str = "nuplan_test") -> None:
        self.map_cache, self.map_env = os.path.expanduser(map_cache), map_env
        self._maps: dict[str, Any] = {}

    def city_map(self, location: str) -> Any:
        """Vector map of a nuPlan location in the world frame of the logs, loaded once."""
        import copy
        from pathlib import Path

        from trajdata.maps.map_api import MapAPI

        if location not in self._maps:
            name = f"{self.map_env}:{MAP_OF_LOCATION[location]}"
            vec_map = copy.deepcopy(MapAPI(Path(self.map_cache)).get_map(name, **MAP_PARAMS))
            vec_map.__post_init__()
            vec_map.compute_search_indices()
            self._maps[location] = vec_map
        return self._maps[location]

    def region(self, vec_map: Any, bbox: np.ndarray, height: float) -> Any:
        """Drivable area inside a bounding box: union of the lane polygons and the seam-closed union of the road areas.

        Args:
            vec_map: Vector map (a city map, or the local map of a simulated scene).
            bbox: Bounding box xmin, ymin, xmax, ymax in the frame of the map.
            height: Ego height, used only on maps with elevation.

        Returns:
            A prepared shapely geometry.
        """
        import shapely
        from eval.scorers import offroad
        from shapely.geometry import Polygon
        from trajdata.maps.vec_map_elements import MapElementType

        holder = _MapHolder(vec_map)
        has_tree = offroad._has_map_element_kdtree
        if not has_tree(holder, MapElementType.ROAD_AREA) or has_tree(holder, MapElementType.ROAD_EDGE):
            raise ValueError("the scorer would not use lanes and road areas on this map; the labels do not cover it")
        lanes: list[tuple[Any, float]] = []
        heights: list[np.ndarray] = []
        for lane in vec_map.lanes or []:
            has_edges = lane.left_edge is not None
            lines = [lane.center.points] + ([lane.left_edge.points, lane.right_edge.points] if has_edges else [])
            points = np.concatenate([np.asarray(p)[:, :2] for p in lines], 0)
            pad = 0.0 if has_edges else LANE_WIDTH_FALLBACK_M / 2
            if not _overlaps(np.array([*(points.min(0) - pad), *(points.max(0) + pad)]), bbox):
                continue
            centre = np.asarray(lane.center.points, dtype=np.float64)[:, :3]
            parts = _polygon_parts(offroad._get_lane_polygon(lane))
            lanes += [(part, float(np.median(centre[:, 2])) if centre.shape[1] == 3 else 0.0) for part in parts]
            heights += [centre[:, 2]] * (len(parts) if centre.shape[1] == 3 else 0)
        z = np.concatenate(heights or [np.zeros(1)])
        if np.ptp(z) > 0.01 and abs(float(np.median(z))) > 1e-6:
            lanes = [(part, h) for part, h in lanes if abs(h - height) <= ELEVATION_GATE_M]
        polygons = [part for part, _ in lanes]
        areas = []
        for area in (vec_map.elements.get(MapElementType.ROAD_AREA, {}) or {}).values():
            exterior = np.asarray(area.exterior_polygon.points, dtype=np.float64)[:, :2]
            if _overlaps(np.array([*exterior.min(0), *exterior.max(0)]), bbox):
                areas.append(area)
        if areas:
            polygons += _polygon_parts(offroad._road_area_union(holder, areas))
        polygons = [Polygon(_rings(p)[0], _rings(p)[1:]) for p in polygons]
        area_union = shapely.union_all([p if p.is_valid else p.buffer(0) for p in polygons])
        shapely.prepare(area_union)
        return area_union

    @staticmethod
    def clip(area: Any, corners: np.ndarray) -> list[np.ndarray]:
        """Rings of the part of a drivable area inside a polygon given by its corners."""
        from shapely.geometry import Polygon

        return [ring for part in _polygon_parts(area.intersection(Polygon(corners))) for ring in _rings(part)]


class _MapHolder:
    """Object with the ``vec_map`` attribute that the scorer's road-area union reads."""

    def __init__(self, vec_map: Any) -> None:
        self.vec_map = vec_map


def label_log(index: Mapping[str, np.ndarray], rows: np.ndarray, area: Any) -> dict[str, np.ndarray]:
    """Label rasters and human margins of the frames of one log.

    Args:
        index: Arrays of the frame index (``index_frames``).
        rows: Index rows of the log.
        area: A ``DrivableArea`` (or an object with the same ``city_map``, ``region`` and ``clip``).

    Returns:
        ``rows``, ``raster`` (n, height, width) int8 and ``human_margin`` (n, 64) float32.
    """
    pose = np.asarray(index["pose"], np.float64)[rows]
    human = np.asarray(index["human"], np.float64)[rows]
    points = [pose[:, :2]]
    for j in range(len(rows)):
        future = human[j][np.isfinite(human[j]).all(1)]
        if len(future):
            points.append(road_users.compose(pose[j, [0, 1, 3]], future)[:, :2])
    points = np.concatenate(points)
    bbox = np.array([*(points.min(0) - REGION_PAD_M), *(points.max(0) + REGION_PAD_M)])
    vec_map = area.city_map(str(index["location"][rows[0]]))
    drivable = area.region(vec_map, bbox, float(np.median(pose[:, 2])))
    rasters = np.zeros((len(rows), WINDOW.height, WINDOW.width), np.int8)
    for j in range(len(rows)):
        ego = pose[j, [0, 1, 3]]
        rasters[j] = raster_label(area.clip(drivable, window_corners_world(ego)), ego)
    return {"rows": rows, "raster": rasters, "human_margin": plan_margins(human, rasters)}


def _label_log_task(rows: np.ndarray) -> dict[str, np.ndarray]:
    """Pool worker of ``build_frame_rows``."""
    return label_log(_WORKER["index"], rows, _WORKER["area"])


def _pool_map(task: Any, items: Sequence[Any], workers: int) -> Iterator[Any]:
    """Map over a forked pool; the workers share ``_WORKER`` copy-on-write."""
    if workers <= 1:
        yield from map(task, items)
        return
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        yield from pool.imap(task, items, chunksize=1)


def build_frame_rows(index_path: str, out_dir: str, area: Any, workers: int = 1, shard_rows: int = 8192) -> None:
    """Build the frame rows: one label raster per indexed frame.

    Args:
        index_path: Frame index written by ``index_frames``.
        out_dir: Row directory to write.
        area: A ``DrivableArea``; its city maps are loaded here, before the worker processes fork.
        workers: Worker processes, one log per task.
        shard_rows: Rows per shard.
    """
    with np.load(index_path, allow_pickle=False) as z:
        index = {name: np.asarray(z[name]) for name in z.files}
    logs = index["log"].astype(str)
    for location in sorted(set(index["location"].astype(str).tolist())):
        area.city_map(location)
    _WORKER.update(index=index, area=area)
    tasks = [np.nonzero(logs == log)[0] for log in sorted(set(logs.tolist()))]
    count = len(logs)
    rasters: dict[int, np.ndarray] = {}
    human_margin = np.full((count, PLAN_STEPS), np.nan, np.float32)
    for result in _pool_map(_label_log_task, tasks, workers):
        for j, row in enumerate(result["rows"]):
            rasters[int(row)] = result["raster"][j]
            human_margin[row] = result["human_margin"][j]
    fields = {name: index[name] for name in ("key", "log", "speed", "pose", "dataset_index")}
    fields["human_margin"] = human_margin
    for shard, start in enumerate(range(0, count, shard_rows)):
        rows = np.arange(start, min(start + shard_rows, count))
        block = np.stack([rasters[int(i)] for i in rows])
        part = {name: values[rows] for name, values in fields.items()}
        write_rows(out_dir, shard, {**part, "on_road": on_road_at_start(block)}, block)


def read_simulation(rollout: Mapping[str, str]) -> tuple[Any, Any, float]:
    """Read one rollout the way the evaluator of AlpaSim does.

    Args:
        rollout: A mapping from ``find_rollouts``.

    Returns:
        The evaluator's ``SimulationResult``, the local vector map of the scene and the shrink factor the
        evaluator applies to the boxes of the other road users.
    """
    import asyncio

    from alpasim_runtime.config import UserSimulatorConfig
    from alpasim_runtime.scene_loader import build_scene_loader
    from alpasim_utils.logs import async_read_pb_log
    from alpasim_utils.yaml_utils import load_yaml_dict
    from eval.accumulator import EvalDataAccumulator
    from eval.data import SimulationResult
    from eval.schema import EvalConfig
    from omegaconf import OmegaConf

    if rollout["user_config"] not in _WORKER:
        user = OmegaConf.create(load_yaml_dict(rollout["user_config"]))
        user = OmegaConf.merge(OmegaConf.structured(UserSimulatorConfig), user)
        _WORKER[rollout["user_config"]] = build_scene_loader(user)
    config = OmegaConf.merge(EvalConfig, OmegaConf.load(rollout["eval_config"]))
    config.video.render_video = False
    accumulator = EvalDataAccumulator(cfg=config)

    async def read() -> None:
        async for message in async_read_pb_log(rollout["log_file"]):
            accumulator.handle_message(message)

    asyncio.run(read())
    loader = _WORKER[rollout["user_config"]]
    vec_map = loader.get_data_source(accumulator.session_metadata.scene_id).map
    scenario = accumulator.build_scenario_eval_input(run_uuid=None, run_name="labels", vec_map=vec_map)
    simulation = SimulationResult.from_scenario_input(scenario, config)
    cache = getattr(getattr(loader, "_provider", None), "_cache", None)
    if cache is not None:
        cache.clear()  # the loader keeps a copy of every map it has served
    return simulation, vec_map, float(config.vehicle.vehicle_shrink_factor)


def _track(trajectory: Any, to_rear_axle: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Times and poses (x, y, yaw) of an evaluator trajectory; with ``to_rear_axle`` the box-centre poses of the ego
    vehicle are moved to the rear axle."""
    times = np.asarray(trajectory.timestamps_us).astype(np.int64)
    xy = np.asarray(trajectory.positions, np.float64).reshape(len(times), -1)[:, :2]
    poses = np.column_stack([xy, np.asarray(trajectory.yaws, np.float64).reshape(-1)])
    return times, poses if to_rear_axle is None else road_users.compose(poses, to_rear_axle)


def _rear_axle_at(trajectory: Any, times_us: np.ndarray, to_rear_axle: np.ndarray) -> np.ndarray:
    """Rear-axle poses (n, 4) as x, y, z, yaw of an ego trajectory at given times, by the evaluator's interpolation."""
    poses = trajectory.interpolate_poses_list(np.asarray(times_us, dtype=np.uint64))
    xyz = np.asarray([np.asarray(p.vec3, dtype=np.float64) for p in poses]).reshape(-1, 3)
    centre = np.column_stack([xyz[:, :2], [float(p.yaw()) for p in poses]])
    axle = road_users.compose(centre, to_rear_axle)
    return np.column_stack([axle[:, :2], xyz[:, 2], axle[:, 2]])


def _human_futures(trajectory: Any, times_us: np.ndarray, pose: np.ndarray, to_rear_axle: np.ndarray) -> np.ndarray:
    """Recorded human future (n, 64, 3) of every replan in the ego frame of the replan; NaN outside the recording."""
    recorded = np.asarray(trajectory.timestamps_us, np.int64)
    out = np.full((len(times_us), PLAN_STEPS, 3), np.nan, np.float32)
    for j, time_us in enumerate(times_us):
        steps = time_us + road_users.STEP_US * (np.arange(PLAN_STEPS) + 1)
        inside = (steps >= recorded[0]) & (steps <= recorded[-1])
        if inside.any():
            future = _rear_axle_at(trajectory, steps[inside], to_rear_axle)[:, [0, 1, 3]]
            out[j, inside] = road_users.compose(road_users.inverse(pose[j, [0, 1, 3]]), future)
    return out


def _log_of_scene(scene: str) -> str:
    """Log name of a scene id ``<log>-<16 hex digits>``."""
    head, _, tail = str(scene).rpartition("-")
    return head if head and len(tail) == 16 else str(scene)


def read_metrics(path: str, names: Sequence[str]) -> dict[str, dict[int, float]]:
    """Per-step metrics of a rollout.

    Args:
        path: ``metrics.parquet`` of the rollout, with columns ``name``, ``timestamps_us`` and ``values``.
        names: Metric names to read.

    Returns:
        Metric name to a mapping from time in microseconds to value.
    """
    columns = ["name", "timestamps_us", "values"]
    try:
        import polars

        table = polars.read_parquet(path, columns=columns).to_dict(as_series=False)
    except ImportError:
        import pyarrow.parquet

        table = pyarrow.parquet.read_table(path, columns=columns).to_pydict()
    out: dict[str, dict[int, float]] = {}
    for name, time_us, value in zip(table["name"], table["timestamps_us"], table["values"], strict=True):
        if name in names and time_us is not None and value is not None:
            out.setdefault(str(name), {})[int(time_us)] = float(value)
    return out


def label_rollout(rollout: Mapping[str, str], features_dir: str, area: Any) -> dict[str, Any]:
    """Rows of all replans of one rollout.

    Args:
        rollout: A mapping from ``find_rollouts``.
        features_dir: Directory of the recorded features (``data.record_features``); the feature file gives the
            replan times, the ego speed and the served plans.
        area: A ``DrivableArea``.

    Returns:
        The row fields of ``data.ROW_FIELDS`` and ``data.ROLLOUT_FIELDS`` plus ``raster``, one entry per replan.
    """
    sim, vec_map, shrink = read_simulation(rollout)
    with np.load(os.path.join(features_dir, rollout["run"], rollout["rollout"] + ".npz"), allow_pickle=False) as feat:
        times_all = np.asarray(feat["time_us"], np.int64)
        speed_all = np.asarray(feat["speed"], np.float64).reshape(-1)
        served_all = np.asarray(feat["served_plan"], np.float64)
    offset = sim.ego_coords_rig_to_aabb_center
    to_centre = np.array([float(np.asarray(offset.vec3)[0]), float(np.asarray(offset.vec3)[1]), float(offset.yaw())])
    to_rear_axle = road_users.inverse(to_centre)
    ego_track = sim.actor_trajectories["EGO"]
    executed = _track(ego_track, to_rear_axle)
    human_track = _track(sim.ego_recorded_ground_truth_trajectory, to_rear_axle)
    keep = (times_all >= executed[0][0]) & (times_all <= executed[0][-1])
    times, speed, served = times_all[keep], speed_all[keep], served_all[keep]
    if not len(times):
        return {}
    pose = _rear_axle_at(ego_track, times, to_rear_axle)
    futures = _human_futures(sim.ego_recorded_ground_truth_trajectory, times, pose, to_rear_axle)
    users = []
    for name, trajectory in sim.actor_trajectories.items():
        if name != "EGO" and len(trajectory):
            t_us, poses = _track(trajectory)
            half = [float(size) / (1.0 - shrink) / 2.0 for size in (trajectory.raabb.size_x, trajectory.raabb.size_y)]
            users.append({"id": str(name), "t_us": t_us, "pose": poses, "half_length": half[0], "half_width": half[1]})
    failure, failure_time = road_users.failure_of_rollout(read_metrics(rollout["metrics"], road_users.FAILURE_METRICS))
    bbox = np.array([*(pose[:, :2].min(0) - REGION_PAD_M), *(pose[:, :2].max(0) + REGION_PAD_M)])
    drivable = area.region(vec_map, bbox, float(np.median(pose[:, 2])))
    tracks = {"executed": executed, "human": human_track, "users": users, "futures": futures}
    return _rollout_rows(rollout, times, speed, pose, served, tracks, (failure, failure_time), drivable, area)


def _rollout_rows(
    rollout: Mapping[str, str],
    times: np.ndarray,
    speed: np.ndarray,
    pose: np.ndarray,
    served: np.ndarray,
    tracks: Mapping[str, Any],
    failure: tuple[int, int],
    drivable: Any,
    area: Any,
) -> dict[str, Any]:
    """Assemble the rows of one rollout from what ``label_rollout`` read; replans without a finite state are skipped."""
    out: dict[str, list[Any]] = {}
    for j, time_us in enumerate(times):
        ego = pose[j, [0, 1, 3]]
        if not (np.isfinite(speed[j]) and np.isfinite(pose[j]).all()):
            continue
        label = road_users.label_replan(
            ego, float(speed[j]), int(time_us), served[j], tracks["executed"], tracks["human"], tracks["users"]
        )
        raster = raster_label(area.clip(drivable, window_corners_world(ego)), ego)
        row = {
            "key": f"{rollout['run']}/{rollout['rollout']}/{int(time_us)}",
            "log": _log_of_scene(rollout["scene"]),
            "speed": np.float32(speed[j]),
            "pose": pose[j],
            "human_margin": plan_margins(tracks["futures"][j][None], raster[None])[0],
            "on_road": bool(on_road_at_start(raster)[0]),
            "dataset_index": np.int64(-1),
            "scene": rollout["scene"],
            "rollout": rollout["rollout"],
            "time_us": np.int64(time_us),
            "failure": np.uint8(failure[0]),
            "failure_time_us": np.int64(failure[1]),
            "near_failure": bool(road_users.near_failure(time_us, failure[1])),
            "road_user_boxes": label["boxes"],
            "road_user_mask": label["mask"],
            "road_user_margin": label["margin"],
            "raster": raster,
        }
        for name, value in row.items():
            out.setdefault(name, []).append(value)
    return out


def _label_rollout_task(rollout: Mapping[str, str]) -> dict[str, Any]:
    """Pool worker of ``build_rollout_rows``."""
    return label_rollout(rollout, _WORKER["features_dir"], _WORKER["area"])


def build_rollout_rows(
    run_dirs: Sequence[str], features_dir: str, out_dir: str, workers: int = 1, shard_rows: int = 8192
) -> None:
    """Build the rollout rows of AlpaSim runs: every replan of every finished rollout that has recorded features.

    Args:
        run_dirs: Run directories of the rollout collection.
        features_dir: Directory of the recorded features.
        out_dir: Row directory to write.
        workers: Worker processes, one rollout per task.
        shard_rows: Rows per shard.
    """
    rollouts = [r for run in run_dirs for r in find_rollouts(run)]
    rollouts = [r for r in rollouts if os.path.isfile(os.path.join(features_dir, r["run"], r["rollout"] + ".npz"))]
    _WORKER.update(features_dir=features_dir, area=DrivableArea())
    columns: dict[str, list[Any]] = {}
    for result in _pool_map(_label_rollout_task, rollouts, workers):
        for name, values in result.items():
            columns.setdefault(name, []).extend(values)
    count = len(columns.get("key", []))
    if not count:
        raise RuntimeError("no rollout row was labelled")
    for shard, start in enumerate(range(0, count, shard_rows)):
        part = {name: np.asarray(values[start : start + shard_rows]) for name, values in columns.items()}
        write_rows(out_dir, shard, part, part.pop("raster"))
