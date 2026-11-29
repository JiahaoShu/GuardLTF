# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The decoder gate: selects, for each replan of a moving car, the refined plan of the road-boundary-aware decoder
or the nominal plan of the frozen planner; its proximity gate scans the corridor of the planned path on the BEV map."""

from __future__ import annotations

import dataclasses
import enum
import logging
import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np

from guardltf import plans
from guardltf.bev import BevGeometry, BevMaps
from guardltf.config import DecoderGateConfig
from guardltf.road_guard import GuardResult

LOG = logging.getLogger(__name__)


# -------------------------------------------------------------------------------------------------- decoder gate


# A corridor scan counts for the next replan only when it is at most this old.
_SCAN_MAX_AGE_US = 750_000
# The first driven replan follows the scene's first planned replan by this long, within the tolerance.
_FIRST_DRIVEN_US = 500_000
_FIRST_DRIVEN_TOLERANCE_US = 250_000
_FOLLOW_YAW_US = 3_000_000

Vehicle = tuple[float, float, float]


class Scan(NamedTuple):
    """The corridor scan of one planned replan."""

    time_us: int
    # False without a usable BEV map.
    valid: bool
    vehicle: Vehicle | None


class Preview(NamedTuple):
    """What the safeguards would make of one forward's plan."""

    pre_guard: np.ndarray
    guarded: np.ndarray
    guard: GuardResult
    rotation_capped: bool
    maps: BevMaps
    offsets_us: Sequence[int]


class Choice(enum.Enum):
    """The gate's decision before the forward."""

    NOMINAL = "nominal"
    REFINED = "refined"
    # First driven replan: the refined plan is checked against the safeguards before it is served.
    CHECK_REFINED = "check refined"
    # First driven replan beside a vehicle: the turn-follow exemption is checked on the nominal forward first.
    CHECK_FOLLOW = "check follow"


@dataclasses.dataclass
class DecoderGateState:
    """Per-scene state of the decoder gate."""

    first_planned_us: int | None = None
    # Speed hysteresis: the gate wants the refined plan.
    wants_refined: bool = False
    # Proximity gate: the previous planned replan's scan (used once) and the latest sighting of a vehicle.
    scan: Scan | None = None
    sighting: tuple[int, Vehicle] | None = None
    # The latest closure by a vehicle: its time, the vehicle and the age of the sighting in s.
    vehicle_closure: tuple[int, Vehicle, float] | None = None
    # Turn-follow exemption: heading at 3 s of the scanned plan, distance of the previous fresh sighting, and the
    # sighting awaiting the check on the first driven replan (vehicle, age, distance).
    scan_yaw: tuple[int, float | None] | None = None
    previous_reach: tuple[int, float] | None = None
    follow_opened: bool = False
    pending_follow: tuple[Vehicle, float, float] | None = None
    # Latches: once a refined plan needed a rotation cap or a straightening, the scene keeps the nominal plan.
    cap_latch_us: int | None = None
    straighten_latch_us: int | None = None


def _first_vehicle(maps: BevMaps, lines: list[np.ndarray], cfg: DecoderGateConfig) -> Vehicle | None:
    """The first vehicle in the corridor around the given centre lines."""
    return first_vehicle(maps.agent, maps.geometry, lines, cfg.corridor_half_width_m, cfg.corridor_probability)


def is_first_driven(state: DecoderGateState, time_us: int) -> bool:
    """Whether this replan is the scene's first driven one, 0.5 s after its first planned replan."""
    if state.first_planned_us is None:
        return False
    return abs(int(time_us) - int(state.first_planned_us) - _FIRST_DRIVEN_US) < _FIRST_DRIVEN_TOLERANCE_US


def _latched(latch_us: int | None, time_us: int) -> bool:
    """Whether a latch set at latch_us holds at time_us."""
    return latch_us is not None and int(time_us) - int(latch_us) >= 0


def _proximity_closure(
    first: bool,
    scan: Scan | None,
    sighting: tuple[int, Vehicle] | None,
    time_us: int,
    cfg: DecoderGateConfig,
) -> tuple[bool, Vehicle | None, float | None]:
    """Whether the proximity gate is closed and, when a vehicle closes it, the vehicle and the age of its sighting."""
    if first or scan is None or not scan.valid or not 0 <= time_us - int(scan.time_us) <= _SCAN_MAX_AGE_US:
        return True, None, None
    if scan.vehicle is not None:
        return True, scan.vehicle, (time_us - int(scan.time_us)) / 1e6
    if sighting is not None and 0 <= time_us - int(sighting[0]) <= int(round(float(cfg.proximity_hold_s) * 1e6)):
        return True, sighting[1], (time_us - int(sighting[0])) / 1e6
    return False, None, None


def _follows_turning_lead(
    vehicle: Vehicle | None,
    previous_reach_m: float | None,
    yaw_deg: float | None,
    speed_mps: float,
    opened: bool,
    cfg: DecoderGateConfig,
) -> bool:
    """The turn-follow test: a vehicle well ahead and to the side that does not come closer, on a left-turning plan."""
    if vehicle is None or previous_reach_m is None or yaw_deg is None:
        return False
    reach_m = math.hypot(float(vehicle[0]), float(vehicle[1]))
    return (
        reach_m >= cfg.follow_reach_m
        and abs(float(vehicle[1])) > cfg.follow_lateral_m
        and reach_m >= float(previous_reach_m)
        and float(yaw_deg) >= (cfg.follow_yaw_continue_deg if opened else cfg.follow_yaw_deg)
        and float(speed_mps) <= cfg.follow_max_speed_mps
    )


def _turn_follow(
    state: DecoderGateState,
    scan: Scan | None,
    scan_yaw: tuple[int, float | None] | None,
    vehicle: Vehicle,
    age_s: float,
    time_us: int,
    speed_mps: float,
    cfg: DecoderGateConfig,
) -> str | None:
    """Judges the exemption for a fresh sighting: "follow" lifts the closure, "check" defers it to the forward."""
    if scan is None or scan.vehicle is None:
        return None
    previous = state.previous_reach
    reach_m = math.hypot(float(vehicle[0]), float(vehicle[1]))
    state.previous_reach = (time_us, reach_m)
    if not float(speed_mps) <= cfg.follow_max_speed_mps:
        return None
    if is_first_driven(state, time_us):
        state.pending_follow = (vehicle, age_s, reach_m)
        return "check"
    scan_us = int(scan.time_us)
    if previous is None or int(previous[0]) != scan_us or scan_yaw is None or int(scan_yaw[0]) != scan_us:
        return None
    follows = _follows_turning_lead(vehicle, previous[1], scan_yaw[1], speed_mps, state.follow_opened, cfg)
    return "follow" if follows else None


def choose(state: DecoderGateState, time_us: int, speed_mps: float, standing: bool, cfg: DecoderGateConfig) -> Choice:
    """
    Decides which decoder plans a replan, from what the scene's earlier replans saw.

    The refined plan is selected while the car moves (speed hysteresis), except on the first planned replan, while
    a vehicle is or recently was within the corridor of the planned path (proximity gate), at high speed (speed
    gate) and once a latch is set.

    Args:
        state: the scene's gate state, updated.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        standing: the standstill module will decide this replan.
        cfg: the gate's parameters.

    Returns:
        the choice; the two CHECK choices are settled by `plan_with_gate`.
    """
    time_us, speed = int(time_us), float(speed_mps)
    if standing or not math.isfinite(speed):
        state.wants_refined = False
    elif state.wants_refined:
        state.wants_refined = not speed < cfg.off_speed_mps
    else:
        state.wants_refined = speed >= cfg.on_speed_mps
    scan, state.scan = state.scan, None
    scan_yaw, state.scan_yaw = state.scan_yaw, None
    state.pending_follow = None
    first = state.first_planned_us is None
    if first:
        state.first_planned_us = time_us
    if not state.wants_refined:
        return Choice.NOMINAL
    closed, vehicle, age_s = _proximity_closure(first, scan, state.sighting, time_us, cfg)
    follow = _turn_follow(state, scan, scan_yaw, vehicle, age_s, time_us, speed, cfg) if vehicle is not None else None
    by_vehicle = vehicle is not None and follow != "follow"
    if follow is not None:
        closed = False
    closed = closed or speed >= cfg.speed_gate_mps
    closed = closed or _latched(state.cap_latch_us, time_us) or _latched(state.straighten_latch_us, time_us)
    if follow == "check" and not closed:
        return Choice.CHECK_FOLLOW
    if follow == "check":
        closed = True
    if by_vehicle and closed:
        state.vehicle_closure = (time_us, vehicle, age_s)
    if closed:
        return Choice.NOMINAL
    if is_first_driven(state, time_us):
        return Choice.CHECK_REFINED
    state.follow_opened = state.follow_opened or follow == "follow"
    return Choice.REFINED


def _refined_stands(
    state: DecoderGateState,
    predictions: Any,
    time_us: int,
    preview: Callable[[Any], Preview | None],
    exempted: bool,
) -> bool:
    """Checks the refined plan of the first driven replan: it stands unless the safeguards would correct it."""
    try:
        previewed = preview(predictions)
        capped = previewed is not None and previewed.rotation_capped
        straightened = previewed is not None and not capped and previewed.guard.edit in ("straighten", "shift")
    except Exception as error:
        LOG.warning(f"decoder gate: preview of the refined plan failed, nominal plan: {type(error).__name__}: {error}")
        capped, straightened = True, False
    if capped and state.cap_latch_us is None:
        state.cap_latch_us = time_us
    if straightened and state.straighten_latch_us is None:
        state.straighten_latch_us = time_us
    if capped or straightened:
        return False
    state.follow_opened = state.follow_opened or exempted
    return True


def _follow_confirmed(
    state: DecoderGateState,
    predictions: Any,
    time_us: int,
    speed_mps: float,
    preview: Callable[[Any], Preview | None],
    cfg: DecoderGateConfig,
) -> bool:
    """Checks the turn-follow exemption on the first driven replan against this replan's own corridor scan."""
    vehicle, age_s, reach_m = state.pending_follow
    state.pending_follow = None
    confirmed = False
    try:
        previewed = preview(predictions)
        if previewed is not None and bool(np.isfinite(previewed.maps.agent).all()):
            lines = centre_lines(previewed.guarded, cfg.corridor_start_m, cfg.corridor_end_m)
            own = _first_vehicle(previewed.maps, lines, cfg)
            yaw = plans.yaw_at(previewed.pre_guard, previewed.offsets_us, _FOLLOW_YAW_US)
            confirmed = _follows_turning_lead(own, reach_m, yaw, speed_mps, state.follow_opened, cfg)
    except Exception as error:
        LOG.warning(f"decoder gate: turn-follow check failed, nominal plan: {type(error).__name__}: {error}")
    if not confirmed:
        state.vehicle_closure = (time_us, vehicle, age_s)
    return confirmed


def plan_with_gate(
    state: DecoderGateState,
    time_us: int,
    speed_mps: float,
    standing: bool,
    run_forward: Callable[[bool], Any],
    preview: Callable[[Any], Preview | None],
    cfg: DecoderGateConfig,
) -> tuple[Any, bool]:
    """
    Runs the planner's forward of one replan with the decoder the gate selects.

    Args:
        state: the scene's gate state, updated.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        standing: the standstill module will decide this replan.
        run_forward: runs one forward of the policy, with the refined decoder when its argument is True.
        preview: tells what the safeguards would make of a forward's plan; None without a BEV map.
        cfg: the gate's parameters.

    Returns:
        the predictions to plan from and whether they are the refined decoder's.
    """
    try:
        choice = choose(state, time_us, speed_mps, standing, cfg)
    except Exception as error:
        LOG.warning(f"decoder gate failed, nominal plan: {type(error).__name__}: {error}")
        choice = Choice.NOMINAL
    if choice is Choice.NOMINAL:
        return run_forward(False), False
    if choice is Choice.REFINED:
        return run_forward(True), True
    exempted = choice is Choice.CHECK_FOLLOW
    nominal = None
    if exempted:
        nominal = run_forward(False)
        if not _follow_confirmed(state, nominal, int(time_us), speed_mps, preview, cfg):
            return nominal, False
    refined = run_forward(True)
    if _refined_stands(state, refined, int(time_us), preview, exempted):
        return refined, True
    return (nominal if exempted else run_forward(False)), False


def observe_plan(
    state: DecoderGateState,
    time_us: int,
    guarded: np.ndarray,
    pre_guard: np.ndarray,
    offsets_us: Sequence[int],
    maps: BevMaps | None,
    refined_was_straightened: bool,
    cfg: DecoderGateConfig,
) -> None:
    """
    Scans the corridor of this replan's plan for the gate's decision on the next replan.

    Args:
        state: the scene's gate state, updated.
        time_us: the time of the replan.
        guarded: the plan after the safeguards.
        pre_guard: the plan before them.
        offsets_us: the time offset of each pose.
        maps: the BEV maps of this replan, if any.
        refined_was_straightened: the road guard straightened or shifted this replan's refined plan.
        cfg: the gate's parameters.
    """
    if refined_was_straightened and is_first_driven(state, time_us) and state.straighten_latch_us is None:
        state.straighten_latch_us = int(time_us)
    vehicle, valid = None, False
    if maps is not None:
        try:
            valid = bool(np.isfinite(maps.agent).all())
            if valid:
                lines = centre_lines(guarded, cfg.corridor_start_m, cfg.corridor_end_m)
                vehicle = _first_vehicle(maps, lines, cfg)
        except Exception as error:
            LOG.warning(f"decoder gate: corridor scan failed, nominal plan next: {type(error).__name__}: {error}")
            vehicle, valid = None, False
    state.scan = Scan(int(time_us), valid, vehicle)
    if vehicle is not None:
        state.sighting = (int(time_us), vehicle)
    try:
        yaw = plans.yaw_at(pre_guard, offsets_us, _FOLLOW_YAW_US)
    except Exception:
        yaw = None
    state.scan_yaw = (int(time_us), yaw)


# ------------------------------------------------------------------------------------------------------ corridor


# A plan shorter than this is standstill jitter; its corridor follows the ego heading instead.
MIN_PATH_M = 1.0
# The corridor continues past the plan's end along the chord of its last metre.
END_CHORD_M = 1.0
# Rear axle to front bumper.
FRONT_BUMPER_M = 4.049
# One array of point-segment pairs up to this size; beyond it segments are handled in groups.
_DIRECT_PAIRS = 65536
_GROUP_SEGMENTS = 8


def _polyline(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points and arc lengths of the polyline from the rear axle through xy, repeated points dropped."""
    points = np.vstack([[0.0, 0.0], np.asarray(xy, dtype=np.float64)])
    step = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))
    points = points[np.concatenate([[True], step > 1e-9])]
    return points, np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])))])


def centre_line(poses_rig: np.ndarray, start_m: float, end_m: float, front_m: float = 0.0) -> np.ndarray:
    """
    Builds one centre line of the corridor for the arc range [start_m, end_m] of a plan.

    Args:
        poses_rig: the planned (x, y, yaw) poses in the rig frame.
        start_m: the arc coordinate the line starts at; negative lies behind the rear axle on the ego heading.
        end_m: the arc coordinate it ends at; past the plan's end it continues straight on.
        front_m: 0 for the rear axle's path, else the distance ahead along each pose's yaw.

    Returns:
        the vertices (num_vertices, 2) of the line in the rig frame.
    """
    poses = np.asarray(poses_rig, dtype=np.float64)
    points, arc = _polyline(poses[:, :2])
    length = float(arc[-1])
    heading = np.array([1.0, 0.0])
    if length < MIN_PATH_M:
        points, arc, length = np.zeros((1, 2)), np.zeros(1), 0.0
    else:
        if front_m > 0.0:
            ahead = float(front_m) * np.stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])], -1)
            points, arc = _polyline(poses[:, :2] + ahead)
            length = float(arc[-1])
        start = length - END_CHORD_M
        chord = points[-1] - np.array([np.interp(start, arc, points[:, 0]), np.interp(start, arc, points[:, 1])])
        norm = math.hypot(float(chord[0]), float(chord[1]))
        if norm > 1e-9:
            heading = chord / norm

    def at(s: float) -> np.ndarray:
        """The point of the line at arc coordinate s."""
        if s <= 0.0:
            return np.array([float(s), 0.0])
        if s >= length:
            return points[-1] + (float(s) - length) * heading
        return np.array([np.interp(s, arc, points[:, 0]), np.interp(s, arc, points[:, 1])])

    inner = points[(arc > start_m) & (arc < end_m)]
    return np.vstack([at(float(start_m))[None, :], inner, at(float(end_m))[None, :]])


def centre_lines(poses_rig: np.ndarray, start_m: float, end_m: float) -> list[np.ndarray]:
    """
    Builds the corridor's centre lines: the rear axle's path and the front bumper's path.

    Args:
        poses_rig: the planned (x, y, yaw) poses in the rig frame.
        start_m: the arc coordinate the corridor starts at.
        end_m: the arc coordinate it ends at.

    Returns:
        the two lines, or one when they coincide.
    """
    rear = centre_line(poses_rig, start_m, end_m)
    front = centre_line(poses_rig, start_m, end_m, FRONT_BUMPER_M)
    return [rear] if np.array_equal(rear, front) else [rear, front]


def _nearest_on_line(x: np.ndarray, y: np.ndarray, line: np.ndarray, width_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Distance of every point to one line and the arc coordinate of its nearest point on it."""
    starts, vectors = line[:-1], np.diff(line, axis=0)
    num_segments, num_points = len(starts), x.size
    squared = vectors[:, 0] * vectors[:, 0] + vectors[:, 1] * vectors[:, 1]
    lengths = np.sqrt(squared)
    group = num_segments if num_points * num_segments <= _DIRECT_PAIRS else _GROUP_SEGMENTS
    best, best_fraction = np.full(num_points, np.inf), np.zeros(num_points)
    best_segment = np.zeros(num_points, dtype=np.int64)
    for first in range(0, num_segments, group):
        last = min(first + group, num_segments)
        low, high = line[first : last + 1].min(axis=0) - width_m, line[first : last + 1].max(axis=0) + width_m
        chosen = np.flatnonzero((x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1]))
        if chosen.size == 0:
            continue
        px = x[chosen, None] - starts[None, first:last, 0]
        py = y[chosen, None] - starts[None, first:last, 1]
        dx, dy = vectors[None, first:last, 0], vectors[None, first:last, 1]
        denominator = np.where(squared[first:last] > 0.0, squared[first:last], 1.0)[None, :]
        fraction = np.clip((px * dx + py * dy) / denominator, 0.0, 1.0)
        ex, ey = px - fraction * dx, py - fraction * dy
        distance2 = ex * ex + ey * ey
        nearest = np.argmin(distance2, axis=1)
        index = np.arange(chosen.size)
        better = distance2[index, nearest] < best[chosen]
        update = chosen[better]
        best[update] = distance2[index, nearest][better]
        best_segment[update] = first + nearest[better]
        best_fraction[update] = fraction[index, nearest][better]
    arc = np.concatenate([[0.0], np.cumsum(lengths)])[best_segment] + best_fraction * lengths[best_segment]
    return np.sqrt(best), arc


def corridor_coordinates(
    x: np.ndarray,
    y: np.ndarray,
    lines: Sequence[np.ndarray],
    width_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Locates rig-frame points in the corridor.

    Args:
        x: the x of the points.
        y: the y of the points.
        lines: the corridor's centre lines.
        width_m: the half width of the corridor.

    Returns:
        per point, the distance to the nearest line within width_m and the smallest arc coordinate of its nearest
        point on such a line; both are inf for a point outside the corridor.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    distance_out, arc_out = np.full(x.size, np.inf), np.full(x.size, np.inf)
    for line in lines:
        line = np.asarray(line, dtype=np.float64)
        if len(line) < 2 or x.size == 0:
            continue
        distance, arc = _nearest_on_line(x, y, line, width_m)
        inside = distance <= width_m
        distance_out = np.where(inside, np.minimum(distance_out, distance), distance_out)
        arc_out = np.where(inside, np.minimum(arc_out, arc), arc_out)
    return distance_out, arc_out


def first_vehicle(
    agent: np.ndarray,
    geometry: BevGeometry,
    lines: Sequence[np.ndarray],
    width_m: float,
    probability: float,
) -> tuple[float, float, float] | None:
    """
    Finds the first vehicle of the corridor on one agent map.

    Args:
        agent: the agent probability map, finite.
        geometry: the raster geometry.
        lines: the corridor's centre lines.
        width_m: the half width of the corridor.
        probability: the probability from which a cell counts as occupied.

    Returns:
        the (x, y, probability) of the occupied cell with the smallest arc coordinate (then the higher probability,
        then the nearer to a line), or None when the corridor is free.
    """
    lines = [np.asarray(line, dtype=np.float64) for line in lines]
    vertices = np.vstack(lines)
    low, high = vertices.min(axis=0) - width_m, vertices.max(axis=0) + width_m
    first_col = max(int(np.floor(geometry.column(low[0]))), 0)
    end_col = min(int(np.floor(geometry.column(high[0]))) + 1, agent.shape[1])
    first_row = max(int(np.floor(geometry.row(low[1]))), 0)
    end_row = min(int(np.floor(geometry.row(high[1]))) + 1, agent.shape[0])
    if end_col <= first_col or end_row <= first_row:
        return None
    cells = np.asarray(agent[first_row:end_row, first_col:end_col], dtype=np.float64)
    rows, cols = np.nonzero(cells >= probability)
    if rows.size == 0:
        return None
    x = geometry.cell_x(first_col + cols)
    y = geometry.cell_y(first_row + rows)
    distance, arc = corridor_coordinates(x, y, lines, width_m)
    inside = np.flatnonzero(distance <= width_m)
    if inside.size == 0:
        return None
    values = cells[rows, cols]
    order = np.lexsort((np.round(distance[inside], 6), -values[inside], np.round(arc[inside], 6)))
    best = inside[order[0]]
    return float(x[best]), float(y[best]), float(values[best])
