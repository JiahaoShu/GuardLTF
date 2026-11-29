# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Plans in the rig frame, (x, y, yaw) poses ahead of the rear axle at the trajectory offsets, and in the rollout's
local frame, as the controller receives them: geometry, cutting, re-timing, travel limits, creep and launch."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


# ----------------------------------------------------------------------------------------------------- rig frame


# The spacing of the knots at which a plan is checked against the BEV map.
KNOT_US = 500_000
# The horizon over which the shape of a plan is judged.
SHAPE_HORIZON_US = 3_000_000


def knots(xy: np.ndarray, offsets_us: Sequence[int]) -> np.ndarray:
    """
    Samples a rig-frame path at its 0.5 s knots.

    Args:
        xy: the planned positions (num_poses, 2 or more).
        offsets_us: the time offset of each pose.

    Returns:
        the positions (num_knots, 2) at 0.5 s, 1.0 s, ... up to the last offset.
    """
    xy = np.asarray(xy, dtype=np.float64)
    offsets = np.asarray(offsets_us, dtype=np.float64)
    num_knots = int(offsets[-1] // KNOT_US) if len(offsets) else 0
    if num_knots < 1:
        return xy[:, :2]
    times = np.arange(1, num_knots + 1, dtype=np.float64) * KNOT_US
    grid = np.concatenate([[0.0], offsets])
    return np.stack(
        [
            np.interp(times, grid, np.concatenate([[0.0], xy[:, 0]])),
            np.interp(times, grid, np.concatenate([[0.0], xy[:, 1]])),
        ],
        -1,
    )


def arc_lengths(poses_rig: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Measures the polyline from the rear axle through the poses.

    Args:
        poses_rig: the planned poses.

    Returns:
        the points with the rear axle (0, 0) first, the segment vectors and the arc length at each pose.
    """
    points = np.vstack([[0.0, 0.0], np.asarray(poses_rig, dtype=np.float64)[:, :2]])
    segments = np.diff(points, axis=0)
    return points, segments, np.cumsum(np.hypot(segments[:, 0], segments[:, 1]))


def length_m(poses_rig: np.ndarray) -> float:
    """Arc length of the plan from the rear axle to its last pose."""
    arc = arc_lengths(poses_rig)[2]
    return float(arc[-1]) if len(arc) else 0.0


def arc_at(poses_rig: np.ndarray, offsets_us: Sequence[int], time_us: float) -> float:
    """
    Reads the arc length a plan has covered at a time.

    Args:
        poses_rig: the planned poses.
        offsets_us: the time offset of each pose.
        time_us: the time after the plan's start.

    Returns:
        the arc length in m, linear in time between two poses.
    """
    arc = np.concatenate([[0.0], arc_lengths(poses_rig)[2]])
    grid = np.concatenate([[0.0], np.asarray(offsets_us, dtype=np.float64)])
    return float(np.interp(float(time_us), grid, arc))


def cut_at_arc(poses_rig: np.ndarray, max_arc_m: float) -> np.ndarray:
    """
    Shortens a plan so that it stops after a given travel.

    Args:
        poses_rig: the planned poses.
        max_arc_m: the arc length at which the plan must end.

    Returns:
        the plan with every pose beyond max_arc_m moved to the point at max_arc_m, heading along its segment; the
        same object when the plan is not longer than max_arc_m.
    """
    poses = np.asarray(poses_rig, dtype=np.float64)
    if len(poses) == 0:
        return poses_rig
    points, segments, arc = arc_lengths(poses)
    limit = max(0.0, float(max_arc_m))
    if not limit < arc[-1]:
        return poses_rig
    index = int(np.searchsorted(arc, limit, side="left"))
    if limit >= arc[index]:
        point = poses[index, :2].copy()
    else:
        start = arc[index - 1] if index > 0 else 0.0
        length = arc[index] - start
        point = points[index] + (limit - start) / length * segments[index] if length > 0.0 else points[index].copy()
    heading = math.atan2(float(segments[index, 1]), float(segments[index, 0]))
    previous_yaw = float(poses[index - 1, 2]) if index > 0 else 0.0
    if abs(heading - previous_yaw) > math.pi:
        heading += 2.0 * math.pi * round((previous_yaw - heading) / (2.0 * math.pi))
    out = poses.copy()
    out[index:, 0] = point[0]
    out[index:, 1] = point[1]
    out[index:, 2] = heading
    return out


def turn_and_offset(poses_rig: np.ndarray, offsets_us: Sequence[int]) -> tuple[float, float]:
    """
    Measures how much a plan turns and leaves the ego heading within 3 s.

    Args:
        poses_rig: the planned poses.
        offsets_us: the time offset of each pose.

    Returns:
        the heading change between the first pose and the pose at 3 s in degrees, and the largest |y| up to 3 s in m.
    """
    poses = np.asarray(poses_rig, dtype=np.float64)
    within = np.nonzero(np.asarray(offsets_us, dtype=np.float64) <= SHAPE_HORIZON_US)[0]
    last = int(within[-1]) if within.size else 0
    turn = abs(math.remainder(float(poses[last, 2]) - float(poses[0, 2]), 2.0 * math.pi))
    return math.degrees(turn), float(np.abs(poses[: last + 1, 1]).max())


def yaw_at(poses_rig: np.ndarray, offsets_us: Sequence[int], time_us: float) -> float | None:
    """
    Reads the heading of a plan at its last pose up to a time.

    Args:
        poses_rig: the planned poses.
        offsets_us: the time offset of each pose.
        time_us: the time after the plan's start.

    Returns:
        the yaw in degrees (left is positive), or None for a plan without a pose up to that time.
    """
    poses = np.asarray(poses_rig, dtype=np.float64)
    count = min(len(poses), len(offsets_us))
    within = np.nonzero(np.asarray(list(offsets_us)[:count], dtype=np.float64) <= time_us)[0]
    if within.size == 0:
        return None
    return math.degrees(float(poses[int(within[-1]), 2]))


def rotated(poses_rig: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotates a plan about the rear axle."""
    poses = np.asarray(poses_rig, dtype=np.float64)
    out = poses.copy()
    cos, sin = math.cos(angle_rad), math.sin(angle_rad)
    out[:, 0] = cos * poses[:, 0] - sin * poses[:, 1]
    out[:, 1] = sin * poses[:, 0] + cos * poses[:, 1]
    out[:, 2] = poses[:, 2] + angle_rad
    return out


def ramped(poses_rig: np.ndarray, offset_m: float) -> np.ndarray:
    """Moves a plan sideways along a ramp that reaches the full offset 10 m ahead; yaws follow the ramp."""
    poses = np.asarray(poses_rig, dtype=np.float64)
    out = poses.copy()
    x, yaw = poses[:, 0], poses[:, 2]
    out[:, 1] = poses[:, 1] + offset_m * np.clip(x / 10.0, 0.0, 1.0)
    slope = np.where((x > 0.0) & (x < 10.0), offset_m / 10.0, 0.0)
    out[:, 2] = yaw + np.arctan2(slope * np.cos(yaw) ** 2, 1.0 + slope * np.sin(yaw) * np.cos(yaw))
    return out


def straightened(poses_rig: np.ndarray, scale: float) -> np.ndarray:
    """Scales the headings of a plan by a factor below 1, keeping the length of every segment."""
    poses = np.asarray(poses_rig, dtype=np.float64)
    out = poses.copy()
    heading = np.unwrap(np.concatenate([[0.0], poses[:, 2]]))
    turn = (scale - 1.0) * 0.5 * (heading[:-1] + heading[1:])
    segments = np.diff(np.vstack([[0.0, 0.0], poses[:, :2]]), axis=0)
    cos, sin = np.cos(turn), np.sin(turn)
    turned = np.stack([cos * segments[:, 0] - sin * segments[:, 1], sin * segments[:, 0] + cos * segments[:, 1]], -1)
    out[:, :2] = np.cumsum(turned, axis=0)
    out[:, 2] = scale * heading[1:]
    return out


def place_on_path(waypoints: np.ndarray, path: np.ndarray) -> np.ndarray:
    """
    Moves the waypoints onto the predicted path, keeping the distance each has travelled.

    Args:
        waypoints: the planned (x, y, yaw) poses.
        path: the predicted path points (num_points, 2 or more), starting ahead of the rear axle.

    Returns:
        the poses on the path with the heading of the path; waypoints beyond the path's end keep their own shape,
        shifted so that the plan passes through the end of the path.
    """
    poses = np.asarray(waypoints, dtype=np.float64)
    origin = np.zeros((1, 2))
    polyline = np.vstack([origin, np.asarray(path, dtype=np.float64)[:, :2]])
    segments = np.diff(polyline, axis=0)
    segment_length = np.maximum(np.sqrt((segments**2).sum(-1)), 1e-6)
    segment_end = np.cumsum(segment_length)
    segment_start = np.concatenate([[0.0], segment_end[:-1]])
    path_length = segment_end[-1]
    points = np.vstack([origin, poses[:, :2]])
    steps = np.diff(points, axis=0)
    step_length = np.maximum(np.sqrt((steps**2).sum(-1)), 1e-6)
    travelled = np.cumsum(step_length)
    index = np.clip(np.searchsorted(segment_start, travelled, side="right") - 1, 0, len(segments) - 1)
    segment = segments[index]
    fraction = (travelled - segment_start[index]) / segment_length[index]
    on_path = polyline[index] + np.minimum(fraction, 1.0)[:, None] * segment
    on_yaw = np.arctan2(segment[:, 1], segment[:, 0])
    end_step = min(int(np.searchsorted(travelled, path_length, side="left")), len(steps) - 1)
    end_step_start = 0.0 if end_step == 0 else travelled[end_step - 1]
    end_fraction = (path_length - end_step_start) / step_length[end_step]
    at_end = points[end_step] + float(np.clip(end_fraction, 0.0, 1.0)) * steps[end_step]
    shift = polyline[-1] - at_end
    beyond = travelled > path_length
    out = poses[:, :3].copy()
    out[:, :2] = np.where(beyond[:, None], poses[:, :2] + shift, on_path)
    out[:, 2] = np.where(beyond, poses[:, 2], on_yaw)
    return out


# --------------------------------------------------------------------------------------------------- local frame


# A planner path shorter than this is standstill jitter and is not followed.
MIN_PATH_M = 1.0
# A launch plan may trail the planner's own plan by this much before it counts as slower.
LAUNCH_LAG_TOLERANCE_M = 0.05
# Past the end of the planner's path a launch continues along the chord of the path's last metre.
END_CHORD_M = 1.0


class LocalPlan(NamedTuple):
    """A plan in the local frame; the first sample is the pose the plan was made at."""

    times_s: np.ndarray
    positions_xy: np.ndarray
    yaws: np.ndarray


def plan_times_s(offsets_us: Sequence[int]) -> np.ndarray:
    """The sample times of a plan: 0 followed by the trajectory offsets in seconds."""
    return np.concatenate([[0.0], np.asarray(offsets_us, dtype=np.float64) * 1e-6])


def distance_ahead(origin: Sequence[float], pose: Sequence[float]) -> float:
    """Distance of a pose from an origin pose (x, y, z, yaw), measured along the origin's heading."""
    yaw = float(origin[3])
    dx, dy = float(pose[0]) - float(origin[0]), float(pose[1]) - float(origin[1])
    return dx * math.cos(yaw) + dy * math.sin(yaw)


def stationary(times_s: np.ndarray, pose: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Positions and yaws of a plan that stays at a pose (x, y, z, yaw)."""
    count = len(times_s)
    return np.tile(np.array([pose[0], pose[1]], dtype=np.float64), (count, 1)), np.full(count, float(pose[3]))


def creep(
    times_s: np.ndarray,
    origin: Sequence[float],
    pose: Sequence[float],
    distance_m: float,
    speed_mps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Builds a creep along the heading of an origin pose that never passes a distance from it.

    Args:
        times_s: the sample times of the plan.
        origin: the (x, y, z, yaw) pose the creep is anchored at.
        pose: the current (x, y, z, yaw) pose; the creep starts at its projection on the origin's heading.
        distance_m: the largest distance from the origin.
        speed_mps: the creep speed.

    Returns:
        the positions and the yaws of the plan.
    """
    origin_x, origin_y, _, origin_yaw = (float(value) for value in origin)
    cos, sin = math.cos(origin_yaw), math.sin(origin_yaw)
    ahead = (float(pose[0]) - origin_x) * cos + (float(pose[1]) - origin_y) * sin
    times = np.asarray(times_s, dtype=np.float64)
    travel = np.minimum(distance_m, max(ahead, 0.0) + speed_mps * (times - times[0]))
    return np.stack([origin_x + travel * cos, origin_y + travel * sin], -1), np.full(len(times), origin_yaw)


def acceleration(plan: LocalPlan, speed_mps: float, horizon_s: float) -> float:
    """
    Estimates the mean longitudinal acceleration a plan asks for.

    Args:
        plan: the plan.
        speed_mps: the ego speed at the plan's start.
        horizon_s: the leading part of the plan to judge.

    Returns:
        2 (s - v t) / t^2 with s the displacement at t = horizon_s along the plan's first heading.
    """
    time = min(float(horizon_s), float(plan.times_s[-1]))
    if time <= 0.0:
        return 0.0
    times, positions = plan.times_s, plan.positions_xy
    point = np.array([np.interp(time, times, positions[:, 0]), np.interp(time, times, positions[:, 1])])
    heading = [math.cos(float(plan.yaws[0])), math.sin(float(plan.yaws[0]))]
    travel = float(np.dot(point - positions[0], heading))
    return 2.0 * (travel - float(speed_mps) * time) / (time * time)


def launch_distance(
    times_s: np.ndarray,
    speed_mps: float,
    acceleration_mps2: float,
    max_speed_mps: float,
) -> np.ndarray:
    """
    Integrates the launch profile v(t) = min(max speed, v0 + a t).

    Args:
        times_s: the times to evaluate.
        speed_mps: the speed v0 at t = 0.
        acceleration_mps2: the acceleration a.
        max_speed_mps: the speed the profile levels off at.

    Returns:
        the distance travelled at each time.
    """
    times = np.asarray(times_s, dtype=np.float64)
    speed = max(0.0, float(speed_mps))
    if speed >= max_speed_mps or acceleration_mps2 <= 0.0:
        return min(speed, max_speed_mps) * times
    ramp_s = (max_speed_mps - speed) / acceleration_mps2
    ramp_m = speed * ramp_s + 0.5 * acceleration_mps2 * ramp_s * ramp_s
    return np.where(
        times <= ramp_s,
        speed * times + 0.5 * acceleration_mps2 * times * times,
        ramp_m + max_speed_mps * (times - ramp_s),
    )


def launch(
    plan: LocalPlan,
    ego_yaw: float,
    speed_mps: float,
    acceleration_mps2: float,
    max_speed_mps: float,
    overrun_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Re-times a plan to the launch profile along the planner's own path.

    Args:
        plan: the planner's plan; its polyline is the path.
        ego_yaw: the ego heading, followed when the path is shorter than MIN_PATH_M.
        speed_mps: the ego speed.
        acceleration_mps2: the launch acceleration.
        max_speed_mps: the launch's top speed.
        overrun_m: how far past the path's end the launch may go, along the chord of the path's last metre.

    Returns:
        the positions and the yaws of the launch plan on the plan's own sample times.
    """
    points = np.asarray(plan.positions_xy, dtype=np.float64)[:, :2]
    travel = launch_distance(np.asarray(plan.times_s, dtype=np.float64), speed_mps, acceleration_mps2, max_speed_mps)
    segments = np.diff(points, axis=0)
    lengths = np.hypot(segments[:, 0], segments[:, 1])
    keep = lengths > 1e-9
    yaw = float(ego_yaw)
    if not float(lengths[keep].sum()) >= MIN_PATH_M:
        direction = np.array([math.cos(yaw), math.sin(yaw)])
        return points[0] + travel[:, None] * direction, np.full(len(travel), yaw)
    starts, vectors, lengths = points[:-1][keep], segments[keep], lengths[keep]
    arc = np.concatenate([[0.0], np.cumsum(lengths)])
    index = np.clip(np.searchsorted(arc[:-1], travel, side="right") - 1, 0, len(lengths) - 1)
    positions = starts[index] + ((travel - arc[index]) / lengths[index])[:, None] * vectors[index]
    heading = np.arctan2(vectors[index, 1], vectors[index, 0])
    path_m = float(arc[-1])
    beyond = travel > path_m
    if beyond.any():
        end = points[int(np.flatnonzero(keep)[-1]) + 1]
        chord_start = path_m - END_CHORD_M
        at = int(np.clip(np.searchsorted(arc, chord_start, side="right") - 1, 0, len(lengths) - 1))
        chord = end - (starts[at] + (chord_start - arc[at]) / lengths[at] * vectors[at])
        if not float(np.hypot(chord[0], chord[1])) > 1e-6:
            chord = vectors[-1]
        direction = chord / float(np.hypot(chord[0], chord[1]))
        heading[beyond] = math.atan2(float(direction[1]), float(direction[0]))
        positions[beyond] = end + (np.minimum(travel[beyond], path_m + float(overrun_m)) - path_m)[:, None] * direction
    heading = yaw + np.remainder(heading - yaw + math.pi, 2.0 * math.pi) - math.pi
    return positions, np.unwrap(heading)


def launch_lags(
    plan: LocalPlan,
    speed_mps: float,
    acceleration_mps2: float,
    max_speed_mps: float,
    horizon_s: float,
) -> bool:
    """
    Tests whether the launch profile would be slower than the planner's own plan.

    Args:
        plan: the planner's plan.
        speed_mps: the ego speed.
        acceleration_mps2: the launch acceleration.
        max_speed_mps: the launch's top speed.
        horizon_s: the leading part of the plan to compare.

    Returns:
        True when the profile trails the plan's own progress by more than the tolerance at a sample within the horizon.
    """
    times = np.asarray(plan.times_s, dtype=np.float64)
    points = np.asarray(plan.positions_xy, dtype=np.float64)[:, :2]
    progress = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])))])
    lag = progress - launch_distance(times, speed_mps, acceleration_mps2, max_speed_mps)
    behind = (times > 0.0) & (times <= float(horizon_s) + 1e-9) & (lag > LAUNCH_LAG_TOLERANCE_M)
    return bool(behind.any())


def follow_path(
    plan: LocalPlan,
    speed_mps: float,
    acceleration_mps2: float,
    max_speed_mps: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Re-times a plan to the launch profile without ever leaving or passing the planner's path.

    Args:
        plan: the planner's plan.
        speed_mps: the ego speed.
        acceleration_mps2: the acceleration of the profile.
        max_speed_mps: its top speed.

    Returns:
        the positions and the yaws on the plan's own sample times, or None for a path shorter than MIN_PATH_M.
    """
    points = np.asarray(plan.positions_xy, dtype=np.float64)[:, :2]
    yaws = np.asarray(plan.yaws, dtype=np.float64)
    lengths = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))
    keep = np.concatenate([[True], lengths > 1e-9])
    arc = np.concatenate([[0.0], np.cumsum(lengths)])[keep]
    if not float(arc[-1]) >= MIN_PATH_M:
        return None
    times = np.asarray(plan.times_s, dtype=np.float64)
    travel = np.minimum(launch_distance(times, speed_mps, acceleration_mps2, max_speed_mps), float(arc[-1]))
    kept = points[keep]
    positions = np.stack([np.interp(travel, arc, kept[:, 0]), np.interp(travel, arc, kept[:, 1])], -1)
    return positions, np.interp(travel, arc, yaws[keep])


def cut_at_travel(
    positions_xy: np.ndarray,
    yaws: np.ndarray,
    start_xy: Sequence[float],
    start_yaw: float,
    max_travel_m: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Shortens a local-frame plan so that it stops after a given travel from a start point.

    Args:
        positions_xy: the positions of the plan.
        yaws: its yaws.
        start_xy: the point the travel is measured from.
        start_yaw: the heading there.
        max_travel_m: the travel at which the plan must end; at or below 0 the plan stays at the start point.

    Returns:
        the positions and yaws of the shortened plan, or None when the plan is not longer than max_travel_m.
    """
    positions = np.asarray(positions_xy, dtype=np.float64)
    yaws = np.asarray(yaws, dtype=np.float64)
    if len(positions) == 0:
        return None
    points = np.vstack([[float(start_xy[0]), float(start_xy[1])], positions])
    segments = np.diff(points, axis=0)
    arc = np.cumsum(np.hypot(segments[:, 0], segments[:, 1]))
    limit = float(max_travel_m)
    if not limit < arc[-1]:
        return None
    out_xy, out_yaw = positions.copy(), yaws.copy()
    if limit <= 0.0:
        out_xy[:, 0], out_xy[:, 1], out_yaw[:] = points[0, 0], points[0, 1], float(start_yaw)
        return out_xy, out_yaw
    index = int(np.searchsorted(arc, limit, side="left"))
    start = arc[index - 1] if index > 0 else 0.0
    length = arc[index] - start
    point = points[index] + (limit - start) / length * segments[index] if length > 0.0 else points[index].copy()
    heading = float(yaws[index - 1]) if index > 0 else float(start_yaw)
    if length > 1e-9:
        previous_yaw = heading
        heading = math.atan2(float(segments[index, 1]), float(segments[index, 0]))
        if abs(heading - previous_yaw) > math.pi:
            heading += 2.0 * math.pi * round((previous_yaw - heading) / (2.0 * math.pi))
    out_xy[index:, 0], out_xy[index:, 1], out_yaw[index:] = point[0], point[1], heading
    return out_xy, out_yaw
