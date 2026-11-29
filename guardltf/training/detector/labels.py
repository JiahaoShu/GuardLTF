# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Labels of the near-field detector, read from the simulator's rollout logs.

The label of a camera frame is the gap ahead of the bumper, measured to the simulator's actor boxes, with its ordered
targets. Frames: `world` is the scene-fixed frame of the simulator; `rig` has its origin at the rear axle, x forward
and y to the left. The gap is measured in the rig frame of the pose a camera frame was rendered from.

A rollout log (`rollout.asl`) is a stream of protobuf `LogEntry` messages, each behind a 4-byte big-endian length. The
handful of fields needed here is decoded with a small wire-format reader, so that no simulator package has to be
installed. Field numbers follow `logging.proto`, `common.proto`, `sensorsim.proto` and `egodriver.proto` of AlpaSim.
Poses are given in the scene-fixed frame; the ego pose logged with the actors is the centre of its box, the rig origin
is the rear axle. A frame is rendered from the rig pose at its start time, 17 ms before the simulation step it belongs
to.
"""

from __future__ import annotations

import dataclasses
import glob
import math
import os
import struct
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

HEAD_DISTANCES_M = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0)
"""Output k of the detector answers "the gap ahead of the bumper is at least HEAD_DISTANCES_M[k] metres"."""

Point = tuple[float, float]
Polygon = list[Point]

# message -> {field number: (name, kind, repeated)}; kinds: u varint, x fixed64, f float, s string, b bytes,
# otherwise the name of a message
_SCHEMA: dict[str, dict[int, tuple[str, str, bool]]] = {
    "Vec3": {1: ("x", "f", False), 2: ("y", "f", False), 3: ("z", "f", False)},
    "Quat": {1: ("w", "f", False), 2: ("x", "f", False), 3: ("y", "f", False), 4: ("z", "f", False)},
    "Pose": {1: ("vec", "Vec3", False), 2: ("quat", "Quat", False)},
    "AABB": {1: ("size_x", "f", False), 2: ("size_y", "f", False), 3: ("size_z", "f", False)},
    "PoseAtTime": {1: ("pose", "Pose", False), 2: ("timestamp_us", "x", False)},
    "Trajectory": {1: ("poses", "PoseAtTime", True)},
    "CameraSpec": {5: ("logical_id", "s", False)},
    "PosePair": {1: ("start_pose", "Pose", False)},
    "RGBRenderRequest": {
        4: ("camera_intrinsics", "CameraSpec", False),
        5: ("frame_start_us", "x", False),
        6: ("frame_end_us", "x", False),
        1013: ("ego_pose", "PosePair", False),
    },
    "AggregatedRenderRequest": {1: ("rgb_requests", "RGBRenderRequest", True)},
    "BatchRGBRenderRequestItem": {2: ("request", "RGBRenderRequest", False)},
    "BatchRGBRenderRequest": {1: ("items", "BatchRGBRenderRequestItem", True)},
    "ActorAABB": {1: ("actor_id", "s", False), 2: ("aabb", "AABB", False)},
    "ActorDefinitions": {1: ("actor_aabb", "ActorAABB", True)},
    "RolloutMetadata": {
        2: ("actor_definitions", "ActorDefinitions", False),
        6: ("transform_ego_coords_rig_to_aabb", "Pose", False),
    },
    "ActorPose": {1: ("actor_id", "s", False), 2: ("actor_pose", "Pose", False)},
    "ActorPoses": {1: ("timestamp_us", "x", False), 2: ("actor_poses", "ActorPose", True)},
    "VehicleDefinition": {4: ("bounding_box", "AABB", False), 5: ("rig_to_bounding_box", "Pose", False)},
    "RolloutSpec": {1: ("vehicle", "VehicleDefinition", False)},
    "DriveSessionRequest": {5: ("rollout_spec", "RolloutSpec", False)},
    "CameraImage": {
        2: ("frame_start_us", "x", False),
        3: ("frame_end_us", "x", False),
        4: ("image_bytes", "b", False),
        5: ("logical_id", "s", False),
    },
    "RolloutCameraImage": {3: ("camera_image", "CameraImage", False)},
    "RolloutEgoTrajectory": {3: ("trajectory", "Trajectory", False)},
    "LogEntry": {
        1: ("rollout_metadata", "RolloutMetadata", False),
        2: ("actor_poses", "ActorPoses", False),
        3: ("render_request", "RGBRenderRequest", False),
        10: ("driver_session_request", "DriveSessionRequest", False),
        11: ("driver_camera_image", "RolloutCameraImage", False),
        12: ("driver_ego_trajectory", "RolloutEgoTrajectory", False),
        21: ("aggregated_render_request", "AggregatedRenderRequest", False),
        30: ("batch_render_request", "BatchRGBRenderRequest", False),
    },
}
_FIELDS = {msg: {name: (kind, rep) for name, kind, rep in spec.values()} for msg, spec in _SCHEMA.items()}
_SCALAR_DEFAULT: dict[str, Any] = {"u": 0, "x": 0, "f": 0.0, "s": "", "b": b""}
_EGO_ID = "EGO"
_MAX_SHUTTER_US = 200_000


def box_corners(cx: float, cy: float, yaw: float, length: float, width: float) -> Polygon:
    """Corners of a box, counter-clockwise.

    Args:
        cx, cy: Box centre.
        yaw: Heading of the box, rad.
        length: Size along the heading, m.
        width: Size across the heading, m.

    Returns:
        The four corners in the frame of the centre.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy = length / 2.0, width / 2.0
    return [(cx + c * dx - s * dy, cy + s * dx + c * dy) for dx, dy in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]


def to_local(points: Iterable[Point], ox: float, oy: float, yaw: float) -> Polygon:
    """Express points in the frame with origin (ox, oy) whose x axis points along `yaw`."""
    c, s = math.cos(yaw), math.sin(yaw)
    return [(c * (x - ox) + s * (y - oy), -s * (x - ox) + c * (y - oy)) for x, y in points]


def _clip_half_plane(polygon: Polygon, a: float, b: float, c: float) -> Polygon:
    """The part of a convex polygon with a x + b y <= c (one Sutherland-Hodgman step)."""
    out: Polygon = []
    n = len(polygon)
    for i in range(n):
        p, q = polygon[i], polygon[(i + 1) % n]
        fp = a * p[0] + b * p[1] - c
        fq = a * q[0] + b * q[1] - c
        if fp <= 0.0:
            out.append(p)
        if (fp < 0.0 < fq) or (fq < 0.0 < fp):
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def clip_to_rectangle(polygon: Polygon, x0: float, x1: float, y0: float, y1: float) -> Polygon:
    """Clip a convex polygon to the axis-aligned rectangle [x0, x1] x [y0, y1]; empty when nothing is left."""
    for a, b, c in ((-1.0, 0.0, -x0), (1.0, 0.0, x1), (0.0, -1.0, -y0), (0.0, 1.0, y1)):
        polygon = _clip_half_plane(polygon, a, b, c)
        if not polygon:
            break
    return polygon


def polygon_area(polygon: Polygon) -> float:
    """Area of a simple polygon (0 for fewer than three corners)."""
    n = len(polygon)
    if n < 3:
        return 0.0
    twice = sum(polygon[i][0] * polygon[(i + 1) % n][1] - polygon[(i + 1) % n][0] * polygon[i][1] for i in range(n))
    return 0.5 * abs(twice)


def nearest_gap(
    boxes: Sequence[Polygon],
    bumper_x: float,
    centre_y: float,
    half_width: float,
    reach_m: float,
    min_area: float = 1e-6,
) -> tuple[float, int]:
    """Gap from the front bumper to the nearest box in the straight corridor ahead.

    The corridor is the rectangle bumper_x <= x <= bumper_x + reach_m, |y - centre_y| <= half_width of the rig
    frame. A box counts when its overlap with the corridor has positive area; boxes behind the bumper are ignored.

    Args:
        boxes: Four-corner polygons in the rig frame.
        bumper_x: Position of the front bumper on the rig's x axis, m.
        centre_y: Lateral position of the ego centre line in the rig frame, m.
        half_width: Half width of the corridor, m.
        reach_m: Length of the corridor, m.
        min_area: Overlaps not larger than this (m^2) are ignored.

    Returns:
        (gap, index): the smallest x of the overlap minus bumper_x (0 for a box that straddles the bumper) and the
        index of that box; (inf, -1) when no box overlaps the corridor.
    """
    best = (math.inf, -1)
    x_end, y_lo, y_hi = bumper_x + reach_m, centre_y - half_width, centre_y + half_width
    for i, box in enumerate(boxes):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        if max(xs) <= bumper_x or min(xs) >= x_end or min(ys) >= y_hi or max(ys) <= y_lo:
            continue
        overlap = clip_to_rectangle(box, bumper_x, x_end, y_lo, y_hi)
        if polygon_area(overlap) <= min_area:
            continue
        gap = max(0.0, min(p[0] for p in overlap) - bumper_x)
        if gap < best[0]:
            best = (gap, i)
    return best


def gap_ahead(
    ego_pose: tuple[float, float, float],
    actors: Sequence[tuple[float, float, float, float, float]],
    bumper_x: float,
    centre_y: float,
    half_width: float,
    reach_m: float = 100.0,
    cap_m: float = 30.0,
) -> float:
    """Gap ahead of the bumper for one camera frame.

    Args:
        ego_pose: Rig pose (x, y, yaw) in the world frame.
        actors: Boxes (centre x, centre y, yaw, length, width) in the world frame.
        bumper_x: Position of the front bumper on the rig's x axis, m.
        centre_y: Lateral position of the ego centre line in the rig frame, m.
        half_width: Half width of the corridor, m.
        reach_m: Length of the corridor, m; a box farther ahead is no lead vehicle.
        cap_m: Largest gap reported, m.

    Returns:
        The gap in metres, at most cap_m; inf when the corridor holds no box.
    """
    ex, ey, eyaw = ego_pose
    far = bumper_x + max(reach_m, cap_m) + 15.0
    boxes = [
        to_local(box_corners(x, y, yaw, length, width), ex, ey, eyaw)
        for x, y, yaw, length, width in actors
        if math.hypot(x - ex, y - ey) <= far
    ]
    gap, index = nearest_gap(boxes, bumper_x, centre_y, half_width, reach_m)
    return min(gap, cap_m) if index >= 0 else math.inf


class ActorTracks:
    """Box-centre poses of every actor over time, interpolated at the time a camera frame was rendered."""

    def __init__(self, samples: Iterable[tuple[int, Sequence[tuple[str, float, float, float]]]]) -> None:
        """Collect the samples per actor.

        Args:
            samples: (timestamp in microseconds, [(actor id, x, y, yaw), ...]) per logged step. A repeated timestamp
                keeps its last sample.
        """
        per_actor: dict[str, dict[int, tuple[float, float, float, float]]] = {}
        for t_us, poses in samples:
            for actor_id, x, y, yaw in poses:
                per_actor.setdefault(actor_id, {})[int(t_us)] = (float(t_us), float(x), float(y), float(yaw))
        self.tracks = {a: np.asarray([d[t] for t in sorted(d)], dtype=np.float64) for a, d in per_actor.items()}
        self.ids = sorted(self.tracks)

    def pose_at(
        self, actor_id: str, t_us: float, max_gap_us: float = 600_000, edge_tol_us: float = 20_000
    ) -> tuple[float, float, float] | None:
        """Pose of an actor at a time.

        Linear interpolation between the two samples around t_us when they are at most max_gap_us apart. The yaw
        takes the short way modulo pi: a box is unchanged by a half turn. Outside the track, or inside a longer
        hole, the nearest sample is used only within edge_tol_us of it.

        Args:
            actor_id: The actor.
            t_us: Time in microseconds.
            max_gap_us: Longest interval between two samples that is interpolated.
            edge_tol_us: How far a single sample is extended.

        Returns:
            (x, y, yaw), or None when the actor is not known at that time.
        """
        a = self.tracks.get(actor_id)
        if a is None:
            return None
        ts, t, n = a[:, 0], float(t_us), len(a)
        if t < ts[0] - edge_tol_us or t > ts[-1] + edge_tol_us:
            return None
        if n == 1:
            return (a[0, 1], a[0, 2], a[0, 3])
        if t <= ts[0]:
            i0, i1, f = 0, 1, 0.0
        elif t >= ts[-1]:
            i0, i1, f = n - 2, n - 1, 1.0
        else:
            i1 = int(np.searchsorted(ts, t, side="right"))
            i0 = i1 - 1
            f = (t - ts[i0]) / (ts[i1] - ts[i0])
        if ts[i1] - ts[i0] > max_gap_us:
            for i in (i0, i1):
                if abs(t - ts[i]) <= edge_tol_us:
                    return (a[i, 1], a[i, 2], a[i, 3])
            return None
        turn = (a[i1, 3] - a[i0, 3] + math.pi / 2.0) % math.pi - math.pi / 2.0
        return (a[i0, 1] + f * (a[i1, 1] - a[i0, 1]), a[i0, 2] + f * (a[i1, 2] - a[i0, 2]), a[i0, 3] + f * turn)


def ordered_targets(gap: np.ndarray, distances: Sequence[float] = HEAD_DISTANCES_M) -> np.ndarray:
    """Targets of the ordered outputs.

    Args:
        gap: Gap per frame in metres, shape [n]; inf for a corridor without a box.
        distances: The increasing head distances.

    Returns:
        float32 [n, K]: 1 where gap >= distances[k], else 0.
    """
    g = np.asarray(gap, dtype=np.float64)[:, None]
    return (g >= np.asarray(distances, dtype=np.float64)[None, :]).astype(np.float32)


def gap_class(gap: np.ndarray, distances: Sequence[float] = HEAD_DISTANCES_M) -> np.ndarray:
    """Class of a gap: the number of head distances it reaches (0 below the first, K from the last on)."""
    return np.searchsorted(np.asarray(distances, dtype=np.float64), np.asarray(gap, dtype=np.float64), side="right")


def class_weights(classes: np.ndarray, n_classes: int, max_ratio: float = 30.0) -> np.ndarray:
    """Class-balanced frame weights over the gap classes.

    The weight of a class is proportional to 1 / (number of its frames), capped at max_ratio times the smallest
    weight and scaled so that the mean weight over the given frames is 1.

    Args:
        classes: Class per training frame (see `gap_class`).
        n_classes: Number of classes, K + 1.
        max_ratio: Cap on the ratio of the largest to the smallest weight.

    Returns:
        The weight per class, shape [n_classes]; 0 for a class without frames.

    Raises:
        ValueError: If all frames fall into one class.
    """
    count = np.bincount(np.asarray(classes), minlength=n_classes).astype(np.float64)
    seen = count > 0
    if seen.sum() < 2:
        raise ValueError(f"the frames fall into a single gap class (counts {count.tolist()}): nothing to learn")
    weights = np.zeros(n_classes)
    weights[seen] = 1.0 / count[seen]
    weights[seen] = np.minimum(weights[seen], weights[seen].min() * max_ratio)
    weights *= count.sum() / float((weights * count).sum())
    return weights


class Message:
    """A decoded message: fields are attributes, absent fields read as their protobuf default."""

    __slots__ = ("_type", "_values")

    def __init__(self, type_name: str) -> None:
        self._type = type_name
        self._values: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        field = _FIELDS[object.__getattribute__(self, "_type")].get(name)
        if field is None:
            raise AttributeError(name)
        kind, repeated = field
        if repeated:
            return []
        return _SCALAR_DEFAULT[kind] if kind in _SCALAR_DEFAULT else Message(kind)

    def has(self, name: str) -> bool:
        """Whether the field was present in the encoded message."""
        return name in self._values


def _varint(buf: Any, pos: int) -> tuple[int, int]:
    """Read one varint at `pos`; returns (value, position after it)."""
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def _field_values(kind: str, wire: Any) -> list[Any]:
    """Convert the wire value of one field to python values (a packed float field gives several)."""
    if kind == "u":
        return [wire]
    if kind == "x":
        return [struct.unpack("<Q", wire)[0]]
    if kind == "f":
        raw = bytes(wire)
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    if kind == "s":
        return [bytes(wire).decode("utf-8", "replace")]
    if kind == "b":
        return [bytes(wire)]
    return [decode_message(kind, wire)]


def decode_message(type_name: str, buf: Any) -> Message:
    """Decode protobuf wire bytes as a message of the schema above; unknown fields are skipped.

    Args:
        type_name: Name of the message in the schema.
        buf: The encoded bytes (bytes or memoryview).

    Returns:
        The decoded message.
    """
    msg = Message(type_name)
    spec = _SCHEMA[type_name]
    pos, end = 0, len(buf)
    while pos < end:
        tag, pos = _varint(buf, pos)
        number, wire_type = tag >> 3, tag & 7
        if wire_type == 0:
            wire, pos = _varint(buf, pos)
        elif wire_type == 1:
            wire, pos = bytes(buf[pos : pos + 8]), pos + 8
        elif wire_type == 2:
            size, pos = _varint(buf, pos)
            wire, pos = buf[pos : pos + size], pos + size
        elif wire_type == 5:
            wire, pos = bytes(buf[pos : pos + 4]), pos + 4
        else:
            raise ValueError(f"unsupported wire type {wire_type} in {type_name}")
        field = spec.get(number)
        if field is None:
            continue
        name, kind, repeated = field
        values = _field_values(kind, wire)
        if repeated:
            msg._values.setdefault(name, []).extend(values)
        else:
            msg._values[name] = values[-1]
    return msg


def iter_log_entries(path: str) -> Iterator[tuple[str, Message]]:
    """Yield (kind, message) for every log entry of a kind in the schema; a truncated tail is dropped.

    Args:
        path: A `rollout.asl` file.

    Yields:
        The name of the entry's field in `LogEntry` and its decoded value.
    """
    with open(path, "rb") as fh:
        data = fh.read()
    view = memoryview(data)
    pos, end = 0, len(data)
    while pos + 4 <= end:
        (size,) = struct.unpack_from(">L", data, pos)
        pos += 4
        if pos + size > end:
            return
        raw, pos = view[pos : pos + size], pos + size
        if size == 0:
            continue
        tag, _ = _varint(raw, 0)
        field = _SCHEMA["LogEntry"].get(tag >> 3)
        if field is not None:
            yield field[0], getattr(decode_message("LogEntry", raw), field[0])


def quat_yaw(quat: Message) -> float:
    """Yaw of a quaternion message (w, x, y, z); an unset quaternion is the identity."""
    if abs(quat.w) + abs(quat.x) + abs(quat.y) + abs(quat.z) < 1e-9:
        return 0.0
    return math.atan2(2.0 * (quat.w * quat.z + quat.x * quat.y), 1.0 - 2.0 * (quat.y * quat.y + quat.z * quat.z))


@dataclasses.dataclass(frozen=True)
class EgoBox:
    """The ego bounding box and where its centre lies in the rig frame."""

    length: float  # m, along the heading
    width: float  # m
    offset_x: float  # m; box centre ahead of the rig origin
    offset_y: float  # m; box centre to the left of the rig origin
    offset_yaw: float  # rad; rotation between rig and box (0 in the simulator)


@dataclasses.dataclass
class RolloutLog:
    """What the detector's data set needs from one rollout log."""

    frames: list[tuple[int, int, bytes]] = dataclasses.field(default_factory=list)
    """(frame start, frame end, encoded image) of the camera, one per end time, sorted; times in microseconds."""
    ego_box: EgoBox | None = None
    ego_centre_poses: list[tuple[int, float, float, float]] = dataclasses.field(default_factory=list)
    """(t_us, x, y, yaw) of the centre of the ego box at the simulation steps."""
    estimated_rig_poses: list[tuple[int, float, float, float]] = dataclasses.field(default_factory=list)
    """(t_us, x, y, yaw) of the rig as sent to the driver (denser than the simulation steps)."""
    actor_sizes: dict[str, tuple[float, float, float]] = dataclasses.field(default_factory=dict)
    actor_poses: list[tuple[int, list[tuple[str, float, float, float]]]] = dataclasses.field(default_factory=list)
    """(t_us, [(actor id, x, y, yaw) of the box centre]) per simulation step, without the ego."""
    render_start_poses: dict[int, tuple[float, float, float] | None] = dataclasses.field(default_factory=dict)
    """Frame end time -> rig pose (x, y, yaw) the frame was rendered from, when the render request logs it."""


def camera_matches(logical_id: str, camera: str) -> bool:
    """Whether a logged camera id names the camera (equal, or ending with its name)."""
    return logical_id == camera or str(logical_id).endswith(camera)


def _ego_box(size: Message, rig_to_box: Message) -> EgoBox:
    offset = rig_to_box.vec
    return EgoBox(float(size.size_x), float(size.size_y), float(offset.x), float(offset.y), quat_yaw(rig_to_box.quat))


def _read_metadata(log: RolloutLog, msg: Message, camera: str) -> None:
    for actor in msg.actor_definitions.actor_aabb:
        box = actor.aabb
        if actor.actor_id == _EGO_ID:
            log.ego_box = _ego_box(box, msg.transform_ego_coords_rig_to_aabb)
        else:
            log.actor_sizes[str(actor.actor_id)] = (float(box.size_x), float(box.size_y), float(box.size_z))


def _read_session_request(log: RolloutLog, msg: Message, camera: str) -> None:
    vehicle = msg.rollout_spec.vehicle
    if log.ego_box is None and float(vehicle.bounding_box.size_x) > 0:
        log.ego_box = _ego_box(vehicle.bounding_box, vehicle.rig_to_bounding_box)


def _read_actor_poses(log: RolloutLog, msg: Message, camera: str) -> None:
    t_us = int(msg.timestamp_us)
    others = []
    for actor in msg.actor_poses:
        vec = actor.actor_pose.vec
        pose = (float(vec.x), float(vec.y), quat_yaw(actor.actor_pose.quat))
        if actor.actor_id == _EGO_ID:
            log.ego_centre_poses.append((t_us, *pose))
        else:
            others.append((str(actor.actor_id), *pose))
    log.actor_poses.append((t_us, others))


def _read_trajectory(log: RolloutLog, msg: Message, camera: str) -> None:
    for item in msg.trajectory.poses:
        vec = item.pose.vec
        log.estimated_rig_poses.append((int(item.timestamp_us), float(vec.x), float(vec.y), quat_yaw(item.pose.quat)))


def _read_camera_image(log: RolloutLog, msg: Message, camera: str) -> None:
    image = msg.camera_image
    if camera_matches(image.logical_id, camera):
        log.frames.append((int(image.frame_start_us), int(image.frame_end_us), bytes(image.image_bytes)))


def _read_render_requests(log: RolloutLog, requests: Sequence[Message], camera: str) -> None:
    for request in requests:
        if not camera_matches(request.camera_intrinsics.logical_id, camera):
            continue
        pose = None
        if request.has("ego_pose"):
            start = request.ego_pose.start_pose
            pose = (float(start.vec.x), float(start.vec.y), quat_yaw(start.quat))
        log.render_start_poses[int(request.frame_end_us)] = pose


_READERS = {
    "rollout_metadata": _read_metadata,
    "driver_session_request": _read_session_request,
    "actor_poses": _read_actor_poses,
    "driver_ego_trajectory": _read_trajectory,
    "driver_camera_image": _read_camera_image,
    "render_request": lambda log, msg, camera: _read_render_requests(log, [msg], camera),
    "aggregated_render_request": lambda log, msg, camera: _read_render_requests(log, msg.rgb_requests, camera),
    "batch_render_request": lambda log, msg, camera: _read_render_requests(
        log, [item.request for item in msg.items], camera
    ),
}


def read_rollout_log(path: str, camera: str = "CAM_F0") -> RolloutLog:
    """Read one rollout log.

    Args:
        path: A `rollout.asl` file.
        camera: Logical id of the camera whose frames are kept.

    Returns:
        The frames of that camera, the ego box and poses, and the boxes and poses of the other actors.
    """
    log = RolloutLog()
    for kind, msg in iter_log_entries(path):
        _READERS[kind](log, msg, camera)
    by_end = {frame[1]: frame for frame in log.frames}
    log.frames = [by_end[end] for end in sorted(by_end)]
    return log


class PoseTrack:
    """Piecewise-linear pose track (x, y, yaw over time); the yaw is unwrapped and the ends are clamped."""

    def __init__(self, rows: Sequence[tuple[float, float, float, float]]) -> None:
        """Build the track from (t_us, x, y, yaw) rows; a repeated timestamp keeps its last row."""
        unique = sorted({int(r[0]): r for r in rows}.values(), key=lambda r: r[0])
        a = np.asarray(unique, dtype=np.float64).reshape(-1, 4)
        self.t, self.x, self.y = a[:, 0], a[:, 1], a[:, 2]
        self.yaw = np.unwrap(a[:, 3]) if len(a) else a[:, 3]

    def __len__(self) -> int:
        return len(self.t)

    def at(self, t_us: float) -> tuple[float, float, float]:
        """Pose (x, y, yaw) at a time in microseconds."""
        t = float(t_us)
        return tuple(float(np.interp(t, self.t, values)) for values in (self.x, self.y, self.yaw))


def ego_tracks(log: RolloutLog, max_estimate_error_m: float = 0.05) -> tuple[PoseTrack, PoseTrack]:
    """Rig pose tracks of the ego.

    The true track converts the logged box-centre poses to the rig origin. The dense track adds the poses sent to
    the driver between the simulation steps, as long as they agree with the true ones.

    Args:
        log: A rollout log with an ego box.
        max_estimate_error_m: Largest distance between the two pose sources for which the denser one is used.

    Returns:
        (dense track, true track).
    """
    ego = log.ego_box
    true_rows = []
    for t_us, x, y, yaw in log.ego_centre_poses:
        c, s = math.cos(yaw), math.sin(yaw)
        rig_x = x - (c * ego.offset_x - s * ego.offset_y)
        rig_y = y - (s * ego.offset_x + c * ego.offset_y)
        true_rows.append((t_us, rig_x, rig_y, yaw))
    error = None
    if true_rows and log.estimated_rig_poses:
        estimate = PoseTrack(log.estimated_rig_poses)
        distances = [
            math.hypot(r[1] - estimate.at(r[0])[0], r[2] - estimate.at(r[0])[1])
            for r in true_rows
            if estimate.t[0] <= r[0] <= estimate.t[-1]
        ]
        error = max(distances) if distances else None
    use_estimate = not true_rows or error is None or error <= max_estimate_error_m
    merged = {int(r[0]): r for r in log.estimated_rig_poses} if use_estimate else {}
    merged.update({int(r[0]): r for r in true_rows})
    return PoseTrack(list(merged.values())), PoseTrack(true_rows)


def label_time(frame_start_us: int, frame_end_us: int) -> int:
    """Time of a frame's labels: its start, the pose it was rendered from (its end if the interval is implausible)."""
    return frame_start_us if 0 <= frame_end_us - frame_start_us <= _MAX_SHUTTER_US else frame_end_us


def render_poses(log: RolloutLog, track: PoseTrack) -> list[tuple[float, float, float]]:
    """Rig pose (x, y, yaw) every frame was rendered from: the logged render pose, else the track at the label time."""
    poses = []
    for start_us, end_us, _ in log.frames:
        logged = log.render_start_poses.get(end_us)
        poses.append(logged if logged is not None else track.at(label_time(start_us, end_us)))
    return poses


def _backward_speed(track: PoseTrack, t_us: float, window_s: float) -> float | None:
    """Mean speed over the window that ends at t_us (arc length over time); None without at least 5 ms of track."""
    t0 = max(float(track.t[0]), t_us - window_s * 1e6)
    dt = (t_us - t0) / 1e6
    if dt < 0.005:
        return None
    xa, ya, yaw_a = track.at(t0)
    xb, yb, yaw_b = track.at(t_us)
    half = 0.5 * (yaw_b - yaw_a)
    mid = 0.5 * (yaw_a + yaw_b)
    arc = half / math.sin(half) if abs(half) > 1e-6 else 1.0
    dx, dy = (xb - xa) / dt * arc, (yb - ya) / dt * arc
    c, s = math.cos(mid), math.sin(mid)
    return math.hypot(c * dx + s * dy, -s * dx + c * dy)


def speed_at(track: PoseTrack, t_us: float, window_s: float = 0.5) -> float:
    """Ego speed at a time: backward difference of the track over `window_s`.

    At the first pose of the track, which has no past, the first segment of the track is used instead.

    Args:
        track: The true rig track.
        t_us: Time in microseconds.
        window_s: Length of the difference window, s.

    Returns:
        The speed in m/s.

    Raises:
        ValueError: If the track has no pose after t_us to take a speed from.
    """
    speed = _backward_speed(track, t_us, window_s)
    if speed is None:
        later = track.t[track.t > t_us + 5000]
        if len(later) == 0:
            raise ValueError(f"no ego pose after t = {t_us} us to take a speed from")
        t_next = float(later[0])
        speed = _backward_speed(track, t_next, (t_next - t_us) / 1e6)
        if speed is None:
            raise ValueError(f"ego speed undefined at t = {t_us} us")
    return speed


class RolloutFile(NamedTuple):
    """One stored rollout: `<run>/**/rollouts/<scene id>/<rollout id>/rollout.asl`."""

    run: str  # name of the run directory
    scene_id: str
    rollout_id: str
    path: str


def find_rollouts(runs: Sequence[str]) -> list[RolloutFile]:
    """List the rollouts of run directories.

    Args:
        runs: Run directories; their names must differ, since the run name is part of every frame's key.

    Returns:
        The rollouts sorted by (run name, scene id, rollout id), so that the order does not depend on `runs`.

    Raises:
        ValueError: If a run name occurs twice or a run holds no rollout log.
    """
    runs = [run.rstrip("/") for run in runs]
    names = [os.path.basename(run) for run in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"run names occur twice: {sorted({n for n in names if names.count(n) > 1})[:3]}")
    found = []
    for run, name in zip(runs, names):
        paths = glob.glob(os.path.join(glob.escape(run), "**", "rollouts", "*", "*", "rollout.asl"), recursive=True)
        if not paths:
            raise ValueError(f"no rollouts/<scene>/<rollout>/rollout.asl under {run}")
        for path in paths:
            rollout_dir = os.path.dirname(path)
            scene_id = os.path.basename(os.path.dirname(rollout_dir))
            found.append(RolloutFile(name, scene_id, os.path.basename(rollout_dir), path))
    return sorted(found, key=lambda r: (r.run, r.scene_id, r.rollout_id))


def decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG or PNG bytes with Pillow.

    Args:
        data: The encoded image.

    Returns:
        uint8 array [H, W, 3], RGB.
    """
    import io

    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
