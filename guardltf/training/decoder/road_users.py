# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Labels of the rollout replans: boxes of the other road users along the plan, and the failure of the rollout.

In the simulator the other road users replay their recorded motion, so their oriented boxes are known at every
future time of a rollout. For each replan the label holds, per plan step, the boxes of the nearest road users at the
absolute time of that step, expressed in the ego frame of the replan, and a mask that says where the road-user hinge
must stay off. A pose is (x, y, yaw) of the rear axle; a box is (centre x, centre y, yaw, half length, half width).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from guardltf.training.decoder.boundary import (
    EGO_LENGTH_M,
    EGO_WIDTH_M,
    MOVING_SPEED_MPS,
    PLAN_STEPS,
    REAR_AXLE_TO_CENTER_M,
    STEPS_3S,
)

STEP_US = 100_000  # microseconds between two plan steps

# Bits of the per-step mask. The hinge acts on a step only when none of the first five bits is set.
MASK_SLOW = 1  # ego speed at the replan below the moving speed
MASK_NO_POSE = 2  # no reference pose at the step, or the step lies outside the recorded drive
MASK_HUMAN_CLOSE = 4  # the recorded human drive itself passes closer than the margin
MASK_UNAVOIDABLE = 8  # even full braking from the replan ends in an overlap within one second
MASK_NO_BOX = 16  # no admissible road user at the step
MASK_EXECUTED = 32  # information: the reference pose is the executed pose, the served plan ended earlier
HINGE_OFF_BITS = MASK_SLOW | MASK_NO_POSE | MASK_HUMAN_CLOSE | MASK_UNAVOIDABLE | MASK_NO_BOX

# Failure of a rollout, in the priority of the simulator's scorer.
FAILURE_NONE, FAILURE_OFF_ROAD, FAILURE_AT_FAULT, FAILURE_CORRIDOR, FAILURE_PROGRESS = 0, 1, 2, 3, 4
FAILURE_METRICS = (
    "eval_relevant",
    "collision_front",
    "collision_lateral",
    "collision_rear",
    "collision_any",
    "offroad",
    "left_corridor_laterally",
    "progress_clipped_rel",
    "progress_rel_to_total",
    "gt_dist_traveled_m",
)


@dataclasses.dataclass(frozen=True)
class RoadUserLabelConfig:
    """Settings of the road-user labels.

    Args:
        margin_m: Margin m_a of the road-user hinge.
        far_m: Road users farther than this from the ego reference pose are ignored.
        behind_m: Road users whose centre lies behind this x in the reference frame are ignored (rear contacts are
            not the ego vehicle's fault).
        brake_mps2: Deceleration of the full-braking profile of the unavoidable mask.
        brake_horizon_s: Horizon of that profile.
        boxes_per_step: Number of nearest boxes stored per plan step.
    """

    margin_m: float = 0.5
    far_m: float = 30.0
    behind_m: float = 0.0
    brake_mps2: float = 6.0
    brake_horizon_s: float = 1.0
    boxes_per_step: int = 4


def wrap_angle(angle: Any) -> np.ndarray:
    """Wrap angles to (-pi, pi].

    Args:
        angle: Angle or array of angles in radians.

    Returns:
        The wrapped angles.
    """
    return (np.asarray(angle, np.float64) + math.pi) % (2 * math.pi) - math.pi


def compose(a: Any, b: Any) -> np.ndarray:
    """Pose ``b`` given in the frame of pose ``a``, expressed in the parent frame of ``a``.

    Args:
        a: Pose or poses (..., 3).
        b: Pose or poses (..., 3).

    Returns:
        The composed poses (..., 3).
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    cos, sin = np.cos(a[..., 2]), np.sin(a[..., 2])
    x = a[..., 0] + cos * b[..., 0] - sin * b[..., 1]
    y = a[..., 1] + sin * b[..., 0] + cos * b[..., 1]
    return np.stack([x, y, a[..., 2] + b[..., 2]], -1)


def inverse(a: Any) -> np.ndarray:
    """Inverse of a pose.

    Args:
        a: Pose or poses (..., 3).

    Returns:
        The inverse poses (..., 3).
    """
    a = np.asarray(a, np.float64)
    cos, sin = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([-(cos * a[..., 0] + sin * a[..., 1]), sin * a[..., 0] - cos * a[..., 1], -a[..., 2]], -1)


def interpolate_track(times_us: Any, poses: Any, at_us: Any, static: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Poses of a recorded track at given times: linear in x and y, shortest arc in yaw.

    Args:
        times_us: Sorted sample times (n,) in microseconds.
        poses: Sample poses (n, 3).
        at_us: Query times (m,).
        static: The track does not move; its first pose holds at every time.

    Returns:
        Poses (m, 3), NaN outside the recorded span, and a validity flag (m,).
    """
    t = np.asarray(times_us, np.float64).reshape(-1)
    p = np.asarray(poses, np.float64).reshape(-1, 3)
    q = np.asarray(at_us, np.float64).reshape(-1)
    out = np.full((len(q), 3), np.nan)
    if len(t) == 0:
        return out, np.zeros(len(q), bool)
    if static:
        out[:] = p[0]
        return out, np.ones(len(q), bool)
    if len(t) == 1:
        out[:] = p[0]
        valid = q == t[0]
        out[~valid] = np.nan
        return out, valid
    valid = (q >= t[0]) & (q <= t[-1])
    j = np.clip(np.searchsorted(t, q, side="right") - 1, 0, len(t) - 2)
    f = np.clip((q - t[j]) / np.maximum(t[j + 1] - t[j], 1e-9), 0.0, 1.0)
    out[:, 0] = p[j, 0] + f * (p[j + 1, 0] - p[j, 0])
    out[:, 1] = p[j, 1] + f * (p[j + 1, 1] - p[j, 1])
    out[:, 2] = p[j, 2] + f * wrap_angle(p[j + 1, 2] - p[j, 2])
    out[~valid] = np.nan
    return out, valid


def footprint_box(pose: Any) -> np.ndarray:
    """Footprint of the ego vehicle at a rear-axle pose, as an oriented box.

    Args:
        pose: Pose or poses (..., 3).

    Returns:
        Boxes (..., 5).
    """
    p = np.asarray(pose, np.float64)
    cos, sin = np.cos(p[..., 2]), np.sin(p[..., 2])
    shape = p[..., 0].shape
    half = (np.broadcast_to(EGO_LENGTH_M / 2, shape), np.broadcast_to(EGO_WIDTH_M / 2, shape))
    centre = (p[..., 0] + REAR_AXLE_TO_CENTER_M * cos, p[..., 1] + REAR_AXLE_TO_CENTER_M * sin)
    return np.stack([*centre, p[..., 2], *half], -1)


def box_corners(boxes: Any) -> np.ndarray:
    """Corners of oriented boxes, counter-clockwise from the front-left corner.

    Args:
        boxes: Boxes (..., 5).

    Returns:
        Corners (..., 4, 2).
    """
    b = np.asarray(boxes, np.float64)
    cos, sin = np.cos(b[..., 2]), np.sin(b[..., 2])
    ex = np.stack([cos * b[..., 3], sin * b[..., 3]], -1)
    ey = np.stack([-sin * b[..., 4], cos * b[..., 4]], -1)
    centre = b[..., :2]
    return np.stack([centre + ex + ey, centre - ex + ey, centre - ex - ey, centre + ex - ey], -2)


def _segment_distance(points: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Distances of points (..., n, 1, 2) to segments (..., 1, m, 2), as (..., n, m)."""
    edge = ends - starts
    edge_sq = np.maximum((edge * edge).sum(-1), 1e-18)
    t = np.clip(((points - starts) * edge).sum(-1) / edge_sq, 0.0, 1.0)
    d = points - (starts + t[..., None] * edge)
    return np.sqrt((d * d).sum(-1))


def box_distance(box: Any, others: Any) -> np.ndarray:
    """Signed distance between one oriented box and several others.

    Args:
        box: One box (5,).
        others: Boxes (n, 5).

    Returns:
        Array (n,): the separation of disjoint boxes, minus the penetration depth of overlapping ones.
    """
    a = np.asarray(box, np.float64).reshape(5)
    b = np.asarray(others, np.float64).reshape(-1, 5)
    n = len(b)
    if n == 0:
        return np.zeros(0)
    ca, cb = box_corners(a), box_corners(b)
    axes_a = np.stack([[math.cos(a[2]), math.sin(a[2])], [-math.sin(a[2]), math.cos(a[2])]])[None].repeat(n, 0)
    axes_b = np.stack(
        [np.stack([np.cos(b[:, 2]), np.sin(b[:, 2])], -1), np.stack([-np.sin(b[:, 2]), np.cos(b[:, 2])], -1)], 1
    )
    axes = np.concatenate([axes_a, axes_b], 1)
    pa = np.einsum("kd,nad->nak", ca, axes)
    pb = np.einsum("nkd,nad->nak", cb, axes)
    overlap = np.minimum(pa.max(-1), pb.max(-1)) - np.maximum(pa.min(-1), pb.min(-1))
    apart = (overlap < 0).any(1)
    out = -overlap.min(1)
    if apart.any():
        cbs = cb[apart]
        d1 = _segment_distance(ca[None, :, None, :], cbs[:, None, :, :], np.roll(cbs, -1, 1)[:, None, :, :])
        d2 = _segment_distance(cbs[:, :, None, :], ca[None, None, :, :], np.roll(ca, -1, 0)[None, None, :, :])
        out[apart] = np.minimum(d1.min((1, 2)), d2.min((1, 2)))
    return out


def braking_distance(speed: float, times_s: Any, decel: float) -> np.ndarray:
    """Distance travelled under constant full braking.

    Args:
        speed: Initial speed in m/s.
        times_s: Times in seconds.
        decel: Deceleration in m/s^2.

    Returns:
        Distances along the heading at those times.
    """
    t = np.asarray(times_s, np.float64)
    t_stop = max(float(speed), 0.0) / decel
    return np.where(t < t_stop, speed * t - 0.5 * decel * t * t, speed * speed / (2.0 * decel))


def _admissible(reference: np.ndarray, boxes: np.ndarray, valid: np.ndarray, cfg: RoadUserLabelConfig) -> np.ndarray:
    """Road users that count at one plan step: recorded at that time, near, and not behind the reference pose."""
    dx, dy = boxes[:, 0] - reference[0], boxes[:, 1] - reference[1]
    ahead = math.cos(reference[2]) * dx + math.sin(reference[2]) * dy
    return valid & (np.hypot(dx, dy) <= cfg.far_m) & (ahead >= cfg.behind_m) & (boxes[:, 3] > 0) & (boxes[:, 4] > 0)


def _reference_poses(
    ego_pose: np.ndarray, served: Any, executed: tuple[Any, Any] | None, step_times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Ego reference pose per plan step: the served plan, then the executed drive where the served plan has ended."""
    reference = np.full((PLAN_STEPS, 3), np.nan)
    mask = np.zeros(PLAN_STEPS, np.uint8)
    if served is not None:
        plan = np.asarray(served, np.float64).reshape(-1, 3)[:PLAN_STEPS]
        finite = np.isfinite(plan).all(1)
        reference[: len(plan)][finite] = plan[finite]
    need = ~np.isfinite(reference).all(1)
    if need.any() and executed is not None:
        poses, valid = interpolate_track(executed[0], executed[1], step_times[need])
        fill = np.nonzero(need)[0][valid]
        reference[fill] = compose(inverse(ego_pose), poses[valid])
        mask[fill] |= MASK_EXECUTED
    return reference, mask


def _boxes_at_steps(
    road_users: Sequence[Mapping[str, Any]], step_times: np.ndarray, to_ego: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Boxes (A, K, 5) of all road users at the plan-step times in the ego frame of the replan, and their validity."""
    boxes = np.full((len(road_users), PLAN_STEPS, 5), np.nan)
    valid = np.zeros((len(road_users), PLAN_STEPS), bool)
    for i, user in enumerate(road_users):
        poses, ok = interpolate_track(user["t_us"], user["pose"], step_times, bool(user.get("static", False)))
        if ok.any():
            boxes[i, ok, :3] = compose(to_ego, poses[ok])
            boxes[i, ok, 3] = float(user["half_length"])
            boxes[i, ok, 4] = float(user["half_width"])
            valid[i] = ok
    return boxes, valid


def _unavoidable(speed: float, boxes: np.ndarray, valid: np.ndarray, cfg: RoadUserLabelConfig) -> bool:
    """True when full braking along the heading of the replan still overlaps a road user within the horizon."""
    if not len(boxes) or not np.isfinite(speed):
        return False
    steps = int(round(cfg.brake_horizon_s / (STEP_US * 1e-6)))
    travelled = braking_distance(float(speed), (np.arange(steps) + 1) * STEP_US * 1e-6, cfg.brake_mps2)
    for j in range(steps):
        pose = np.array([travelled[j], 0.0, 0.0])
        at_step = boxes[:, j]
        ok = _admissible(pose, np.where(valid[:, j][:, None], at_step, 0.0), valid[:, j], cfg)
        if ok.any() and (box_distance(footprint_box(pose), at_step[ok]) < 0).any():
            return True
    return False


def label_replan(
    ego_pose: Sequence[float],
    speed: float,
    time_us: int,
    served: Any,
    executed: tuple[Any, Any] | None,
    human: tuple[Any, Any],
    road_users: Sequence[Mapping[str, Any]],
    cfg: RoadUserLabelConfig = RoadUserLabelConfig(),
) -> dict[str, Any]:
    """Road-user label of one replan.

    Args:
        ego_pose: Rear-axle pose of the ego vehicle at the replan, in the local frame of the scene.
        speed: Ego speed at the replan in m/s.
        time_us: Time of the replan in microseconds.
        served: Plan served at the replan, (64, 3) in the ego frame of the replan, NaN after its end; or None.
        executed: Times (n,) and rear-axle poses (n, 3) of the executed drive in the local frame; or None.
        human: Times (m,) and rear-axle poses (m, 3) of the recorded human drive in the local frame.
        road_users: One mapping per road user with ``id``, ``t_us`` (n,), ``pose`` (n, 3) of the box centre in the
            local frame, ``half_length``, ``half_width`` and optionally ``static``.
        cfg: Label settings.

    Returns:
        ``boxes`` (64, J, 5) float32 of the nearest admissible road users per plan step in the ego frame of the
        replan (NaN-padded), ``margin`` (64,) float32 box-to-box distance to the nearest one (NaN where the hinge
        is off), ``mask`` (64,) uint8 and ``nearest_id``, the road user of the smallest distance within 3 s.
    """
    ego_pose = np.asarray(ego_pose, np.float64).reshape(3)
    step_times = int(time_us) + STEP_US * (np.arange(PLAN_STEPS) + 1)
    reference, mask = _reference_poses(ego_pose, served, executed, step_times)
    missing = ~np.isfinite(reference).all(1)
    mask[missing] |= MASK_NO_POSE
    human_times = np.asarray(human[0], np.int64).reshape(-1)
    first, last = (int(human_times[0]), int(human_times[-1])) if len(human_times) else (0, -1)
    mask[(step_times < first) | (step_times > last)] |= MASK_NO_POSE
    if not (np.isfinite(speed) and float(speed) >= MOVING_SPEED_MPS):
        mask |= MASK_SLOW
    boxes, valid = _boxes_at_steps(road_users, step_times, inverse(ego_pose))
    human_poses, human_valid = interpolate_track(human[0], human[1], step_times)
    human_ego = np.full((PLAN_STEPS, 3), np.nan)
    human_ego[human_valid] = compose(inverse(ego_pose), human_poses[human_valid])
    nearest = np.full((PLAN_STEPS, cfg.boxes_per_step, 5), np.nan, np.float32)
    raw = np.full(PLAN_STEPS, np.nan, np.float32)
    ids = [str(user.get("id", i)) for i, user in enumerate(road_users)]
    nearest_ids = [""] * PLAN_STEPS
    for k in range(PLAN_STEPS):
        if missing[k]:
            continue
        ok = _admissible(reference[k], np.where(valid[:, k][:, None], boxes[:, k], 0.0), valid[:, k], cfg)
        if not ok.any():
            mask[k] |= MASK_NO_BOX
            continue
        candidates = boxes[:, k][ok]
        dist = box_distance(footprint_box(reference[k]), candidates)
        order = np.argsort(dist, kind="stable")[: cfg.boxes_per_step]
        nearest[k, : len(order)] = candidates[order]
        raw[k] = dist[order[0]]
        nearest_ids[k] = ids[np.nonzero(ok)[0][order[0]]]
        human_known = np.isfinite(human_ego[k]).all()
        if human_known and (box_distance(footprint_box(human_ego[k]), candidates) < cfg.margin_m).any():
            mask[k] |= MASK_HUMAN_CLOSE
    if _unavoidable(speed, boxes, valid, cfg):
        mask |= MASK_UNAVOIDABLE
    margin = np.where((mask & HINGE_OFF_BITS) == 0, raw, np.nan).astype(np.float32)
    early = np.isfinite(raw[:STEPS_3S])
    nearest_id = nearest_ids[int(np.nanargmin(np.where(early, raw[:STEPS_3S], np.inf)))] if early.any() else ""
    return {"boxes": nearest, "margin": margin, "mask": mask, "nearest_id": nearest_id}


def _fires(value: Any) -> bool:
    """True for a positive, finite metric value."""
    try:
        return bool(value) and float(value) > 0.0 and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _first_fire(series: Mapping[int, Any] | None, not_before: int | None) -> int | None:
    """Earliest time at which a metric fires, at or after ``not_before``."""
    if not series:
        return None
    times = sorted(int(t) for t, v in series.items() if _fires(v) and (not_before is None or int(t) >= not_before))
    return times[0] if times else None


def _last_value(series: Mapping[int, Any] | None, not_after: int | None) -> float | None:
    """Last value of a metric at or before ``not_after``."""
    if not series:
        return None
    times = sorted(int(t) for t, v in series.items() if v is not None and (not_after is None or int(t) <= not_after))
    if not times:
        return None
    try:
        return float(series[times[-1]])
    except (TypeError, ValueError):
        return None


def failure_of_rollout(
    metrics: Mapping[str, Mapping[int, Any]], progress_threshold: float = 0.8, min_human_distance_m: float = 5.0
) -> tuple[int, int]:
    """Failure of one rollout from the per-step metrics of the simulator's scorer.

    Steps before the first scored step are ignored. The failure is the earliest step with an at-fault collision
    (front or lateral), an off-road exit or a lateral exit from the corridor; ties follow that order. Without such
    a step, a rollout that covers less than ``progress_threshold`` of the human distance is a progress failure.

    Args:
        metrics: Metric name to a mapping from time in microseconds to value (the names of ``FAILURE_METRICS``).
        progress_threshold: Relative progress from which the progress score is full.
        min_human_distance_m: Human distance below which the progress score is always full.

    Returns:
        The failure kind (``FAILURE_*``) and its time in microseconds, -1 without a time.
    """
    scored = metrics.get("eval_relevant")
    start: int | None = None
    if scored:
        start = _first_fire(scored, None)
        if start is None:
            return FAILURE_NONE, -1
    rules = (
        (FAILURE_AT_FAULT, ("collision_front", "collision_lateral")),
        (FAILURE_OFF_ROAD, ("offroad",)),
        (FAILURE_CORRIDOR, ("left_corridor_laterally",)),
    )
    fires = []
    for priority, (kind, names) in enumerate(rules):
        times = [t for t in (_first_fire(metrics.get(n), start) for n in names) if t is not None]
        if times:
            fires.append((min(times), priority, kind))
    if fires:
        time_us, _, kind = min(fires)
        return kind, int(time_us)
    ends = ("collision_any", "collision_front", "collision_rear", "collision_lateral", "offroad")
    cuts = [t for t in (_first_fire(metrics.get(n), start) for n in ends) if t is not None]
    cut = min(cuts) if cuts else None
    progress = _last_value(metrics.get("progress_clipped_rel"), cut)
    if progress is None:
        progress = _last_value(metrics.get("progress_rel_to_total"), cut)
    human_m = _last_value(metrics.get("gt_dist_traveled_m"), cut)
    short = progress is not None and math.isfinite(progress) and progress < progress_threshold
    if short and (human_m is None or human_m >= min_human_distance_m):
        return FAILURE_PROGRESS, -1
    return FAILURE_NONE, -1


def near_failure(times_us: Any, failure_time_us: int, window_s: tuple[float, float] = (3.0, 0.5)) -> np.ndarray:
    """Replans that lie shortly before the failure of their rollout.

    Args:
        times_us: Replan times in microseconds.
        failure_time_us: Time of the failure, negative without one.
        window_s: A replan is near when it lies between ``window_s[0]`` and ``window_s[1]`` seconds before it.

    Returns:
        Boolean array of the shape of ``times_us``.
    """
    t = np.asarray(times_us, np.int64)
    if int(failure_time_us) < 0:
        return np.zeros(t.shape, bool)
    low = int(failure_time_us) - int(round(window_s[0] * 1e6))
    high = int(failure_time_us) - int(round(window_s[1] * 1e6))
    return (t >= low) & (t <= high)
