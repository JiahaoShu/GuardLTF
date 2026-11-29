# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Data set of the near-field detector: front-camera frames of stored rollouts with the gap ahead of the bumper.

Storage, one directory per builder shard:

    <out>/sIIIofNNN/part_KKKKK.npy         uint8 [n, H, W, 3] RGB crops (memory-mappable)
    <out>/sIIIofNNN/part_KKKKK.jsonl       one JSON object per frame; row j belongs to image j ("idx")
    <out>/sIIIofNNN/part_KKKKK.meta.json   written last, so its presence marks a complete part

A frame row holds `log`, `scene_id`, `run`, `rollout_id`, `frame`, `t_us`, `ego_speed` (m/s) and `gap_m` (null when
the corridor ahead holds no box). The data are split by log file: the log id is the scene id without its last
"-<suffix>".
"""

from __future__ import annotations

import dataclasses
import glob
import json
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from guardltf.training.detector.labels import (
    ActorTracks,
    RolloutFile,
    RolloutLog,
    decode_image,
    ego_tracks,
    gap_ahead,
    label_time,
    read_rollout_log,
    render_poses,
    speed_at,
)

SPLIT_NAMES = ("train", "val", "test")
SPLITS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "splits"))
"""The `splits/` directory of the repository, with the log lists `detector_<split>_logs.txt` of the detector."""
_STRING_COLUMNS = ("log", "scene_id", "run", "rollout_id")


class DataError(ValueError):
    """The stored data set is missing, inconsistent or duplicated."""


class SplitError(ValueError):
    """The lists of training, validation and test log files cannot be used."""


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    """What an image and a label of the data set mean; parts built with different values cannot be mixed."""

    camera: str = "CAM_F0"  # logical id of the front camera
    frame_wh: tuple[int, int] = (1920, 1080)  # pixels; a frame of another size is an error
    crop: tuple[int, int, int, int] = (330, 360, 1590, 1080)  # u0, v0, u1, v1 in frame pixels, end exclusive
    out_wh: tuple[int, int] = (448, 256)  # pixels; size of the stored image and of the network input
    margin: float = 0.3  # m; the corridor is the ego width plus this margin on each side
    gap_cap: float = 30.0  # m; larger gaps are stored as this value
    corridor_range: float = 100.0  # m; a box farther ahead is no lead vehicle
    max_interp_gap_s: float = 0.6  # s; longest hole between two actor poses that is interpolated
    edge_tol_s: float = 0.02  # s; an actor is extended this far beyond its first and last pose
    speed_window_s: float = 0.5  # s; window of the backward difference that gives the ego speed

    def __post_init__(self) -> None:
        (width, height), (u0, v0, u1, v1) = self.frame_wh, self.crop
        if not (0 <= u0 < u1 <= width and 0 <= v0 < v1 <= height):
            raise ValueError(f"crop {self.crop} does not fit the {width} x {height} frame")
        aspect_in, aspect_out = (u1 - u0) / (v1 - v0), self.out_wh[0] / self.out_wh[1]
        if abs(aspect_in / aspect_out - 1.0) > 0.01:
            raise ValueError(f"crop {self.crop} and output size {self.out_wh} differ in aspect ratio")
        if self.corridor_range < self.gap_cap:
            raise ValueError("corridor_range must not be smaller than gap_cap")

    def as_dict(self) -> dict[str, Any]:
        """The configuration as stored in the meta file of every part."""
        return json.loads(json.dumps(dataclasses.asdict(self)))


def crop_resize(frames: np.ndarray, crop: Sequence[int], out_wh: Sequence[int]) -> np.ndarray:
    """Crop full frames and resize them to the network input.

    The resize is torch's antialiased bilinear interpolation on the CPU, rounded to uint8; the detector at run time
    repeats exactly these steps.

    Args:
        frames: uint8 [n, H, W, 3] full frames.
        crop: (u0, v0, u1, v1) in frame pixels, end exclusive.
        out_wh: (width, height) of the result.

    Returns:
        uint8 [n, height, width, 3].
    """
    import torch

    u0, v0, u1, v1 = (int(v) for v in crop)
    width, height = int(out_wh[0]), int(out_wh[1])
    t = torch.from_numpy(np.ascontiguousarray(frames[:, v0:v1, u0:u1])).permute(0, 3, 1, 2).float()
    if (t.shape[2], t.shape[3]) != (height, width):
        size = (height, width)
        t = torch.nn.functional.interpolate(t, size=size, mode="bilinear", antialias=True, align_corners=False)
    return t.round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()


def decode_frames(log: RolloutLog, cfg: DatasetConfig, decode: Callable[[bytes], np.ndarray]) -> np.ndarray:
    """Decode the frames of a rollout to uint8 [n, H, W, 3]; a frame of another size than cfg.frame_wh is an error."""
    width, height = cfg.frame_wh
    images = []
    for k, (_, _, data) in enumerate(log.frames):
        image = np.asarray(decode(data))
        if image.dtype != np.uint8 or image.shape != (height, width, 3):
            raise ValueError(f"frame {k} decodes to {image.shape} {image.dtype}, expected ({height}, {width}, 3) uint8")
        images.append(image)
    return np.stack(images)


def _boxes_at(
    tracks: ActorTracks, sizes: Mapping[str, tuple[float, float, float]], t_us: float, cfg: DatasetConfig
) -> list[tuple[float, float, float, float, float]]:
    """Boxes (x, y, yaw, length, width) of the actors known at a time; actors without a box size are skipped."""
    boxes = []
    for actor_id in tracks.ids:
        size = sizes.get(actor_id)
        if size is None or size[0] <= 0.0 or size[1] <= 0.0:
            continue
        pose = tracks.pose_at(actor_id, t_us, cfg.max_interp_gap_s * 1e6, cfg.edge_tol_s * 1e6)
        if pose is not None:
            boxes.append((*pose, size[0], size[1]))
    return boxes


def frame_labels(log: RolloutLog, cfg: DatasetConfig) -> list[dict[str, Any]]:
    """Labels of every frame of one rollout.

    Args:
        log: The rollout log.
        cfg: Label settings.

    Returns:
        One row per frame: `frame`, `t_us` (the time the frame was rendered for), `ego_speed` (m/s, backward
        difference of the true pose track) and `gap_m` (None when the corridor ahead holds no box).

    Raises:
        ValueError: If the log lacks frames, the ego box or ego poses.
    """
    if not log.frames:
        raise ValueError(f"no frames of camera {cfg.camera} in the log")
    ego = log.ego_box
    if ego is None:
        raise ValueError("the log has no ego box")
    if abs(ego.offset_yaw) > 1e-3:
        raise ValueError(f"the ego box is rotated against the rig by {ego.offset_yaw:.4f} rad")
    track, true_track = ego_tracks(log)
    if len(true_track) < 2:
        raise ValueError(f"fewer than 2 true ego poses: {len(true_track)}")
    bumper_x = ego.offset_x + ego.length / 2.0
    half_width = ego.width / 2.0 + cfg.margin
    actors = ActorTracks(log.actor_poses)
    rows = []
    for k, ((start_us, end_us, _), pose) in enumerate(zip(log.frames, render_poses(log, track))):
        t_us = label_time(start_us, end_us)
        boxes = _boxes_at(actors, log.actor_sizes, t_us, cfg)
        gap = gap_ahead(pose, boxes, bumper_x, ego.offset_y, half_width, cfg.corridor_range, cfg.gap_cap)
        speed = speed_at(true_track, t_us, cfg.speed_window_s)
        gap_m = None if math.isinf(gap) else round(gap, 3)
        rows.append({"frame": k, "t_us": int(t_us), "ego_speed": round(speed, 4), "gap_m": gap_m})
    return rows


def process_rollout(
    path: str, cfg: DatasetConfig, decode: Callable[[bytes], np.ndarray] = decode_image
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Images and label rows of one rollout log.

    Args:
        path: A `rollout.asl` file.
        cfg: Data set settings.
        decode: Decoder of the logged image bytes.

    Returns:
        (uint8 images [n, h, w, 3], label rows).
    """
    log = read_rollout_log(path, cfg.camera)
    rows = frame_labels(log, cfg)
    images = crop_resize(decode_frames(log, cfg, decode), cfg.crop, cfg.out_wh)
    return images, rows


def log_of_scene(scene_id: str) -> str:
    """Log file of a scene: the scene id without its last "-<suffix>"."""
    return str(scene_id).rsplit("-", 1)[0]


def _part_base(out_dir: str, shard: tuple[int, int], part: int) -> str:
    return os.path.join(out_dir, f"s{shard[0]:03d}of{shard[1]:03d}", f"part_{part:05d}")


def _write_json(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def write_part(base: str, images: np.ndarray, rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> None:
    """Write one part; the meta file goes last, so a part without it is incomplete."""
    os.makedirs(os.path.dirname(base), exist_ok=True)
    for ext in (".meta.json", ".npy", ".jsonl"):
        if os.path.exists(base + ext):
            os.remove(base + ext)
    with open(base + ".npy.tmp", "wb") as fh:
        np.save(fh, images)
    os.replace(base + ".npy.tmp", base + ".npy")
    with open(base + ".jsonl.tmp", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    os.replace(base + ".jsonl.tmp", base + ".jsonl")
    _write_json(base + ".meta.json", meta)


def _part_is_done(base: str, keys: list[list[str]], cfg: Mapping[str, Any]) -> bool:
    """Whether a finished part holds exactly these rollouts; a part of other rollouts or settings is an error."""
    if not os.path.isfile(base + ".meta.json"):
        return False
    with open(base + ".meta.json") as fh:
        meta = json.load(fh)
    if meta.get("keys") != keys or meta.get("cfg") != cfg:
        raise DataError(f"{base} was built from other rollouts or settings; use a new output directory")
    return True


def _build_part(
    base: str,
    chunk: Sequence[RolloutFile],
    cfg: DatasetConfig,
    decode: Callable[[bytes], np.ndarray],
    meta: dict[str, Any],
) -> tuple[int, list[dict[str, str]]]:
    """Process the rollouts of one part and write it; a failing rollout is recorded and skipped."""
    width, height = cfg.out_wh
    images, rows, errors = [], [], []
    for rollout in chunk:
        try:
            crops, labels = process_rollout(rollout.path, cfg, decode)
        except Exception as exc:  # noqa: BLE001 - one unreadable rollout must not stop the build
            message = f"{type(exc).__name__}: {exc}"[:300]
            errors.append({"run": rollout.run, "rollout_id": rollout.rollout_id, "error": message})
            continue
        for label in labels:
            ids = {"log": log_of_scene(rollout.scene_id), "scene_id": rollout.scene_id, "run": rollout.run}
            rows.append({**ids, "rollout_id": rollout.rollout_id, **label, "idx": len(rows)})
        images.append(crops)
    stacked = np.concatenate(images) if images else np.zeros((0, height, width, 3), dtype=np.uint8)
    write_part(base, stacked, rows, {**meta, "n_frames": len(rows), "errors": errors})
    return len(rows), errors


def build_dataset(
    rollouts: Sequence[RolloutFile],
    out_dir: str,
    cfg: DatasetConfig | None = None,
    shard: tuple[int, int] = (0, 1),
    part_rollouts: int = 100,
    decode: Callable[[bytes], np.ndarray] = decode_image,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Build the parts of one shard; finished parts are skipped, so an interrupted build can be repeated.

    Args:
        rollouts: All rollouts in the order of `find_rollouts`.
        out_dir: Data set directory.
        cfg: Data set settings (default: those of the detector of GuardLTF).
        shard: (i, n): this call processes the rollouts whose position modulo n is i. Use the same n for every
            call that writes to `out_dir`.
        part_rollouts: Rollouts per part file.
        decode: Decoder of the logged image bytes.
        log: Receives one progress line per part.

    Returns:
        Counts: `parts_skipped`, `parts_built`, `rollouts`, `errors`, `frames`.

    Raises:
        DataError: If a finished part holds other rollouts or settings, or the first five rollouts all fail.
    """
    cfg = cfg or DatasetConfig()
    mine = [r for i, r in enumerate(rollouts) if i % shard[1] == shard[0]]
    stats = {"parts_skipped": 0, "parts_built": 0, "rollouts": 0, "errors": 0, "frames": 0}
    for part, start in enumerate(range(0, len(mine), part_rollouts)):
        chunk = mine[start : start + part_rollouts]
        base = _part_base(out_dir, shard, part)
        keys = [[r.run, r.rollout_id] for r in chunk]
        if _part_is_done(base, keys, cfg.as_dict()):
            stats["parts_skipped"] += 1
            continue
        meta = {"cfg": cfg.as_dict(), "keys": keys, "shard": list(shard), "part": part}
        n_frames, errors = _build_part(base, chunk, cfg, decode, meta)
        stats["parts_built"] += 1
        stats["rollouts"] += len(chunk)
        stats["errors"] += len(errors)
        stats["frames"] += n_frames
        if stats["errors"] == stats["rollouts"] >= 5:
            raise DataError(f"the first {stats['errors']} rollouts all failed, e.g. {errors[0]['error']}")
        log(f"part {part}: {len(chunk) - len(errors)} rollouts, {len(errors)} errors, {n_frames} frames")
    return stats


@dataclasses.dataclass
class FrameIndex:
    """All frames of a data set as column arrays."""

    parts: list[str]  # base path of every part
    columns: dict[str, np.ndarray]  # log, scene_id, run, rollout_id, frame, part, idx, ego_speed, gap_m (inf = free)
    cfg: dict[str, Any]

    def __len__(self) -> int:
        return len(self.columns["frame"])

    def __getitem__(self, name: str) -> np.ndarray:
        return self.columns[name]

    @property
    def image_hw(self) -> tuple[int, int]:
        """(height, width) of the stored images."""
        return int(self.cfg["out_wh"][1]), int(self.cfg["out_wh"][0])


def _read_part(base: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Meta and frame rows of one finished part, checked against each other."""
    with open(base + ".meta.json") as fh:
        meta = json.load(fh)
    for ext in (".npy", ".jsonl"):
        if not os.path.isfile(base + ext):
            raise DataError(f"part {base} has a meta file but no {ext}")
    with open(base + ".jsonl") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if len(rows) != int(meta["n_frames"]):
        raise DataError(f"{base}.jsonl has {len(rows)} rows, its meta says {meta['n_frames']}")
    if any(int(row["idx"]) != j for j, row in enumerate(rows)):
        raise DataError(f"{base}.jsonl: the rows are not numbered 0..n-1")
    return meta, rows


def _columns(rows: Sequence[Mapping[str, Any]], part_of: Sequence[int]) -> dict[str, np.ndarray]:
    """Column arrays of the frame rows; frames stored twice or with a wrong log id are an error."""
    columns: dict[str, np.ndarray] = {"part": np.asarray(part_of, dtype=np.int64)}
    for name in _STRING_COLUMNS:
        columns[name] = np.asarray([str(row[name]) for row in rows], dtype=object)
    for name in ("frame", "idx"):
        columns[name] = np.asarray([int(row[name]) for row in rows], dtype=np.int64)
    columns["ego_speed"] = np.asarray([float(row["ego_speed"]) for row in rows], dtype=np.float64)
    gaps = [np.inf if row["gap_m"] is None else float(row["gap_m"]) for row in rows]
    columns["gap_m"] = np.asarray(gaps, dtype=np.float64)
    keys = set(zip(columns["run"], columns["rollout_id"], columns["frame"].tolist()))
    if len(keys) != len(rows):
        raise DataError("frames are stored twice (overlapping data set directories or builder shards?)")
    if any(log != log_of_scene(scene) for log, scene in zip(columns["log"], columns["scene_id"])):
        raise DataError("a stored log id is not the scene id without its suffix")
    return columns


def load_index(data_dirs: Iterable[str]) -> FrameIndex:
    """Read the frame rows of every finished part.

    Args:
        data_dirs: Data set directories written by `build_dataset`.

    Returns:
        The index over all frames.

    Raises:
        DataError: If no part is found, parts were built with different settings, or frames are stored twice.
    """
    data_dirs = list(data_dirs)
    bases = []
    for directory in data_dirs:
        metas = sorted(glob.glob(os.path.join(glob.escape(directory), "s*of*", "part_*.meta.json")))
        if not metas:
            raise DataError(f"no finished part under {directory}")
        bases += [path[: -len(".meta.json")] for path in metas]
    cfg, rows, part_of = None, [], []
    for number, base in enumerate(bases):
        meta, part_rows = _read_part(base)
        if cfg is None:
            cfg = meta["cfg"]
        elif meta["cfg"] != cfg:
            raise DataError(f"parts built with different settings cannot be mixed: {bases[0]} and {base}")
        rows += part_rows
        part_of += [number] * len(part_rows)
    if not rows:
        raise DataError(f"the data set under {data_dirs} has no frame")
    return FrameIndex(bases, _columns(rows, part_of), cfg)


def load_images(index: FrameIndex, select: np.ndarray, max_gb: float | None = None, threads: int = 8) -> np.ndarray:
    """Load stored images into memory.

    Args:
        index: The frame index.
        select: Frame numbers of the index, in any order.
        max_gb: Refuse to load more than this many gigabytes.
        threads: Parts read in parallel.

    Returns:
        uint8 [len(select), H, W, 3] in the order of `select`.

    Raises:
        DataError: If the images exceed `max_gb` or a part file has an unexpected shape.
    """
    from concurrent.futures import ThreadPoolExecutor

    select = np.asarray(select, dtype=np.int64)
    height, width = index.image_hw
    need_gb = len(select) * height * width * 3 / 1e9
    if max_gb is not None and need_gb > max_gb:
        raise DataError(f"loading {len(select)} frames needs {need_gb:.1f} GB, above the limit of {max_gb:.1f} GB")
    out = np.empty((len(select), height, width, 3), dtype=np.uint8)
    part, row = index["part"][select], index["idx"][select]

    def load_part(number: int) -> None:
        """Copy the selected rows of one part file into `out`."""
        positions = np.nonzero(part == number)[0]
        positions = positions[np.argsort(row[positions], kind="stable")]
        stored = np.load(index.parts[number] + ".npy", mmap_mode="r")
        if stored.dtype != np.uint8 or stored.shape[1:] != (height, width, 3):
            raise DataError(f"{index.parts[number]}.npy has shape {stored.shape} {stored.dtype}")
        out[positions] = stored[row[positions]]

    with ThreadPoolExecutor(max(1, threads)) as pool:
        list(pool.map(load_part, np.unique(part).tolist()))
    return out


def split_files(directory: str = SPLITS_DIR) -> dict[str, str]:
    """Paths of the log lists `detector_<split>_logs.txt` in a directory, by split name."""
    return {name: os.path.join(directory, f"detector_{name}_logs.txt") for name in SPLIT_NAMES}


def read_log_list(path: str) -> list[str]:
    """Read a split file: one log id per line (first token); empty lines and lines starting with # are ignored.

    Raises:
        SplitError: If the file is missing or empty, lists a log twice, or lists scene ids instead of log ids.
    """
    if not os.path.isfile(path):
        raise SplitError(f"split file not found: {path}")
    with open(path) as fh:
        ids = [line.split()[0] for line in fh if line.strip() and not line.lstrip().startswith("#")]
    if not ids:
        raise SplitError(f"split file {path} lists no log id")
    if len(set(ids)) != len(ids):
        raise SplitError(f"split file {path} lists a log id twice")
    scenes = [i for i in ids if re.search(r"-[0-9a-f]{16}$", i)]
    if scenes:
        raise SplitError(f"{path}: {scenes[0]!r} looks like a scene id; the split is by log id (no '-<16 hex>' suffix)")
    return ids


def check_disjoint(splits: Mapping[str, Iterable[str]]) -> None:
    """Refuse lists of log ids that share a log.

    Raises:
        SplitError: Naming every pair of splits with a common log.
    """
    sets = {name: set(ids) for name, ids in splits.items()}
    names = list(sets)
    shared = [
        f"{a} / {b} share {len(sets[a] & sets[b])} log(s), e.g. {sorted(sets[a] & sets[b])[0]}"
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if sets[a] & sets[b]
    ]
    if shared:
        raise SplitError("the splits overlap: " + "; ".join(shared))


def split_masks(logs: np.ndarray, splits: Mapping[str, Iterable[str]]) -> dict[str, np.ndarray]:
    """Frame masks of the splits.

    Args:
        logs: Log id per frame.
        splits: Split name -> log ids.

    Returns:
        Split name -> boolean mask over the frames. Frames of logs in no split are in no mask.

    Raises:
        SplitError: If the splits overlap or a split matches no frame.
    """
    check_disjoint(splits)
    masks = {}
    for name, ids in splits.items():
        wanted = set(ids)
        masks[name] = np.fromiter((log in wanted for log in logs.tolist()), dtype=bool, count=len(logs))
        if not masks[name].any():
            raise SplitError(f"split {name!r} ({len(wanted)} logs) matches no frame of the data set")
    return masks
