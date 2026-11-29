# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Two of the targeted checks: the close-up, in which a car whose plan rests far behind a standing lead vehicle moves up
to it along its heading, and the drift correction, which moves a nearly straight plan that drifts to the right beside a
vehicle to the left along a ramp."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np

from guardltf import plans
from guardltf.bev import BevMaps, footprint, footprint_risk
from guardltf.config import CloseUpConfig, DriftCorrectionConfig, SafeguardsConfig, StripConfig
from guardltf.plans import LocalPlan
from guardltf.replan import PlanFacts
from guardltf.road_guard import AGENT_SLACK, GuardResult


# ------------------------------------------------------------------------------------------------------ close-up


# The car counts as stopping below this speed when its plan comes to rest.
_STOPPING_SPEED_MPS = 1.5
_ACCELERATION_MPS2 = 1.0
# A plan comes to rest when it moves less than this over its last second.
_REST_M = 0.2
_REST_WINDOW_S = 1.0
# The lead stands when its estimated speed stays within this for this long.
_LEAD_STANDS_MPS = 0.5
_LEAD_STANDS_S = 0.5
# Two readings give a lead speed when they are this far apart in time.
_READING_INTERVAL_S = (0.2, 1.5)
# No close-up for this long after the moving-safety module shortened a plan.
_AFTER_STOP_US = 2_000_000
# A running close-up continues down to this much above the target gap.
_CONTINUE_M = 0.25
_MAX_LATERAL_M = 0.5
_MAX_TURN_DEG = 10.0
_FOOT_PAD_M = 0.3


@dataclasses.dataclass
class CloseUpState:
    """Per-scene memory of the close-up."""

    # The previous reading with a lead: time, bumper gap and ego position.
    previous: tuple[int, float, float, float] | None = None
    lead_stands_since_us: int | None = None
    last_stop_us: int | None = None
    # The previous replan served the close-up.
    running: bool = False


def close_up_distance(times_s: np.ndarray, speed_mps: float, max_speed_mps: float, end_m: float) -> np.ndarray:
    """
    Integrates the close-up profile: towards max_speed_mps, then a stop exactly at end_m.

    Args:
        times_s: the times to evaluate.
        speed_mps: the speed at t = 0.
        max_speed_mps: the cruise speed of the close-up.
        end_m: the distance at which it comes to rest.

    Returns:
        the distance travelled at each time.
    """
    times = np.maximum(np.asarray(times_s, dtype=np.float64), 0.0)
    speed = float(speed_mps) if math.isfinite(float(speed_mps)) and float(speed_mps) > 0.0 else 0.0
    end_m, rate = float(end_m), _ACCELERATION_MPS2
    if not end_m > 0.0:
        return np.zeros_like(times)
    if speed * speed / (2.0 * rate) >= end_m:
        braking = speed * speed / (2.0 * end_m)
        clipped = np.minimum(times, speed / braking)
        return np.minimum(speed * clipped - 0.5 * braking * clipped * clipped, end_m)
    if speed <= max_speed_mps:
        peak, sign = min(float(max_speed_mps), math.sqrt(rate * end_m + 0.5 * speed * speed)), 1.0
    else:
        peak, sign = float(max_speed_mps), -1.0
    ramp_s = abs(peak - speed) / rate
    ramp_m = abs(peak * peak - speed * speed) / (2.0 * rate)
    stop_m = peak * peak / (2.0 * rate)
    cruise_s = max(end_m - ramp_m - stop_m, 0.0) / peak
    in_ramp = np.minimum(times, ramp_s)
    in_cruise = np.clip(times - ramp_s, 0.0, cruise_s)
    in_stop = np.clip(times - ramp_s - cruise_s, 0.0, peak / rate)
    travel = speed * in_ramp + sign * 0.5 * rate * in_ramp * in_ramp + peak * in_cruise + peak * in_stop
    return np.minimum(travel - 0.5 * rate * in_stop * in_stop, end_m)


def _track_lead(state: CloseUpState, time_us: int, gap_m: float | None, pose: Sequence[float] | None) -> float | None:
    """Estimates the lead's speed from two readings and keeps the time since which it stands."""
    if gap_m is None or pose is None:
        state.previous = state.lead_stands_since_us = None
        return None
    previous = state.previous
    state.previous = (time_us, float(gap_m), float(pose[0]), float(pose[1]))
    interval_s = None if previous is None else (time_us - int(previous[0])) / 1e6
    if interval_s is None or not _READING_INTERVAL_S[0] <= interval_s <= _READING_INTERVAL_S[1]:
        state.lead_stands_since_us = time_us
        return None
    yaw = float(pose[3])
    moved = (state.previous[2] - previous[2]) * math.cos(yaw) + (state.previous[3] - previous[3]) * math.sin(yaw)
    lead_speed = (state.previous[1] - previous[1] + moved) / interval_s
    if state.lead_stands_since_us is None or not abs(lead_speed) <= _LEAD_STANDS_MPS:
        state.lead_stands_since_us = time_us
    return lead_speed


def _progress(plan: LocalPlan) -> tuple[np.ndarray, float, float]:
    """Progress of a plan along its first heading (never decreasing), its largest lateral offset and turn."""
    positions = np.asarray(plan.positions_xy, dtype=np.float64)
    yaws = np.asarray(plan.yaws, dtype=np.float64)
    cos, sin = math.cos(float(yaws[0])), math.sin(float(yaws[0]))
    dx, dy = positions[:, 0] - positions[0, 0], positions[:, 1] - positions[0, 1]
    progress = np.maximum.accumulate(np.maximum(dx * cos + dy * sin, 0.0))
    turn = np.abs(np.remainder(yaws - float(yaws[0]) + math.pi, 2.0 * math.pi) - math.pi)
    return progress, float(np.abs(dy * cos - dx * sin).max()), float(turn.max())


def _comes_to_rest(plan: LocalPlan) -> bool:
    """Whether the plan moves less than _REST_M over its last second."""
    times = np.asarray(plan.times_s, dtype=np.float64)
    positions = np.asarray(plan.positions_xy, dtype=np.float64)
    start = max(float(times[-1]) - _REST_WINDOW_S, float(times[0]))
    at_start = np.array([np.interp(start, times, positions[:, 0]), np.interp(start, times, positions[:, 1])])
    return float(np.hypot(*positions[-1] - at_start)) < _REST_M


def _footprint_risk(times_s: np.ndarray, travel: np.ndarray, maps: BevMaps) -> tuple[float, float]:
    """Highest off-road and agent probability under the padded footprint along the close-up."""
    num_knots = int(math.floor(float(times_s[-1]) / 0.5 + 1e-9))
    if num_knots < 1:
        return 0.0, 0.0
    at_knots = np.interp(0.5 * np.arange(1, num_knots + 1, dtype=np.float64), times_s, travel)
    return footprint_risk(np.stack([at_knots, np.zeros(num_knots)], -1), maps, num_knots, footprint(_FOOT_PAD_M))


def close_up(
    state: CloseUpState,
    plan: LocalPlan,
    time_us: int,
    speed_mps: float,
    pose: Sequence[float] | None,
    facts: PlanFacts,
    planner_serves: bool,
    cfg: CloseUpConfig,
    strip: StripConfig,
    risk_threshold: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Replaces a plan that rests far behind a standing lead by a close-up to the target gap.

    Args:
        state: the scene's close-up memory, updated on every call.
        plan: the plan about to be served.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        pose: the ego pose (x, y, z, yaw), if known.
        facts: what the plan stage read on this replan.
        planner_serves: the plan is the planner's own, outside any launch window.
        cfg: the close-up's parameters.
        strip: the strip.
        risk_threshold: the road guard's off-road threshold.

    Returns:
        the positions and yaws of the close-up along the plan's first heading, or None to keep the plan.
    """
    lead_m = facts.lead_m if facts.has_maps and facts.readings_ok else None
    gap_m = None if lead_m is None else float(lead_m) - strip.start_m
    lead_speed = _track_lead(state, time_us, gap_m, pose)
    if facts.stop_served:
        state.last_stop_us = time_us
    after_stop = state.last_stop_us is not None and time_us - state.last_stop_us < _AFTER_STOP_US
    was_running, state.running = state.running, False
    if not planner_serves or facts.maps is None or facts.stop_served or after_stop or not facts.guard.clear:
        return None
    if not (float(speed_mps) < _STOPPING_SPEED_MPS and _comes_to_rest(plan)):
        return None
    stands_s = None if state.lead_stands_since_us is None else (time_us - state.lead_stands_since_us) / 1e6
    lead_stands = lead_speed is not None and abs(lead_speed) <= _LEAD_STANDS_MPS
    if gap_m is None or not lead_stands or stands_s is None or not stands_s >= _LEAD_STANDS_S - 1e-9:
        return None
    progress, lateral_m, turn_rad = _progress(plan)
    min_rest_gap_m = cfg.gap_m + _CONTINUE_M if was_running else cfg.min_rest_gap_m
    if not gap_m <= cfg.max_lead_gap_m or not gap_m - float(progress[-1]) >= min_rest_gap_m:
        return None
    if not lateral_m <= _MAX_LATERAL_M or not math.degrees(turn_rad) <= _MAX_TURN_DEG:
        return None
    times = np.asarray(plan.times_s, dtype=np.float64)
    travel = np.maximum(progress, close_up_distance(times, float(speed_mps), cfg.max_speed_mps, gap_m - cfg.gap_m))
    offroad, agent = _footprint_risk(times, travel, facts.maps)
    if not offroad < risk_threshold or not agent < strip.probability:
        return None
    state.running = True
    positions = np.asarray(plan.positions_xy, dtype=np.float64)
    yaw = float(np.asarray(plan.yaws, dtype=np.float64)[0])
    out = np.stack([positions[0, 0] + travel * math.cos(yaw), positions[0, 1] + travel * math.sin(yaw)], -1)
    out[0] = positions[0]
    return out, np.full(len(travel), yaw, dtype=np.float64)


# ---------------------------------------------------------------------------------------------- drift correction


# A closure of the proximity gate by a vehicle: its time, the vehicle (x, y, probability), the age of the sighting.
VehicleClosure = tuple[int, tuple[float, float, float], float]

# The pose at 3 s on the 0.1 s grid.
_POSE_3S = 29
# The rule must hold on this many planned replans in a row.
_REPLANS_TO_ARM = 2
# Largest product of curvature and offset used for the yaw of the moved plan.
_MAX_CURVATURE_OFFSET = 0.5


@dataclasses.dataclass
class DriftCorrectionState:
    """Per-scene state of the drift correction."""

    first_planned_us: int | None = None
    # The rule can still arm; it arms at most once and only early in the scene.
    watching: bool = True
    consecutive: int = 0
    last_slot_s: float | None = None
    armed: bool = False
    finished: bool = False
    # Travel booked since arming and the time and speed of the previous planned replan.
    booked_m: float = 0.0
    previous: tuple[int, float] | None = None

    def stop(self) -> None:
        """Ends the correction for the scene after an internal error."""
        self.watching = False
        self.finished = self.finished or self.armed


def yaw_and_offset_at_3s(poses_rig: np.ndarray) -> tuple[float, float] | None:
    """Heading in degrees (unwrapped from the rear axle) and y of the pose at 3 s; None for a shorter plan."""
    poses = np.asarray(poses_rig, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[0] <= _POSE_3S:
        return None
    yaw = np.degrees(np.unwrap(np.concatenate([[0.0], poses[:, 2]])))[1:]
    return float(yaw[_POSE_3S]), float(poses[_POSE_3S, 1])


def shifted_left(
    poses_rig: np.ndarray,
    offset_m: float,
    ramp_m: float,
    booked_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Moves a plan to the left along the booked ramp.

    Args:
        poses_rig: the planned (x, y, yaw) poses.
        offset_m: the full offset of the ramp.
        ramp_m: the travel over which the offset builds up.
        booked_m: the travel already driven on the ramp; no offset is added at the rear axle itself.

    Returns:
        the moved plan, each pose displaced along its own left normal with the yaw of the offset curve, and the
        displacement of each pose.
    """
    poses = np.asarray(poses_rig, dtype=np.float64)
    points = np.vstack([[0.0, 0.0], poses[:, :2]])
    arc = np.cumsum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])))
    start = min(1.0, booked_m / ramp_m)
    offset = offset_m * (np.clip((booked_m + arc) / ramp_m, 0.0, 1.0) - start)
    slope = np.where((booked_m + arc > 0.0) & (booked_m + arc < ramp_m), offset_m / ramp_m, 0.0)
    heading = np.unwrap(poses[:, 2])
    grows = len(arc) >= 3 and bool(np.all(np.diff(arc) > 1e-6))
    curvature = np.gradient(heading, arc) if grows else np.zeros_like(arc)
    signed, signed_slope = -1.0 * offset, -1.0 * slope
    bend = np.clip(curvature * signed, -_MAX_CURVATURE_OFFSET, _MAX_CURVATURE_OFFSET)
    out = poses.copy()
    out[:, 0] = poses[:, 0] + signed * np.sin(poses[:, 2])
    out[:, 1] = poses[:, 1] - signed * np.cos(poses[:, 2])
    out[:, 2] = poses[:, 2] - np.arctan2(signed_slope, 1.0 + bend)
    return out, offset


def _vehicle_beside(closure: VehicleClosure | None, time_us: int) -> tuple[float, float] | None:
    """The vehicle that closed the proximity gate on this replan, seen on the previous replan, as it is logged."""
    if closure is None or int(closure[0]) != int(time_us):
        return None
    if not abs(float(f"{float(closure[2]):.1f}") - 0.5) < 1e-6:
        return None
    return float(f"{float(closure[1][0]):.1f}"), float(f"{float(closure[1][1]):.1f}")


def _watch(
    state: DriftCorrectionState,
    time_us: int,
    speed_mps: float,
    speed_logged: float,
    pre_guard: np.ndarray,
    stops_allowed: bool,
    vehicle: tuple[float, float] | None,
    cfg: DriftCorrectionConfig,
) -> None:
    """Arms the correction once the rule has held on two planned replans in a row, early in the scene."""
    slot_s = round((int(time_us) - int(state.first_planned_us)) / 1e6 * 2) / 2
    if slot_s > cfg.latest_s + 1e-9:
        state.watching = False
        return
    if slot_s == state.last_slot_s:
        return
    state.last_slot_s = slot_s
    # The rule reads the plan and the speed as they are logged: float32 poses, three decimals.
    at_3s = yaw_and_offset_at_3s(np.asarray(pre_guard, dtype="<f4"))
    holds = bool(
        at_3s is not None
        and slot_s >= 0.499999999
        and stops_allowed
        and cfg.min_speed_mps <= speed_logged <= cfg.max_speed_mps
        and abs(at_3s[0]) <= cfg.max_yaw_deg
        and at_3s[1] <= -cfg.drift_m
        and vehicle is not None
        and abs(vehicle[1]) <= cfg.max_vehicle_lateral_m
    )
    state.consecutive = state.consecutive + 1 if holds else 0
    if state.consecutive >= _REPLANS_TO_ARM:
        state.watching = False
        state.armed, state.finished, state.booked_m, state.previous = True, False, 0.0, (int(time_us), speed_mps)


def _moved_on_road(
    served: np.ndarray,
    offsets_us: Sequence[int],
    maps: BevMaps,
    booked_m: float,
    foot: np.ndarray,
    cfg: DriftCorrectionConfig,
    guard_cfg: SafeguardsConfig,
) -> np.ndarray:
    """The plan moved along the ramp when it passes the road guard's candidate test, else the plan itself."""
    shifted, _ = shifted_left(served, cfg.offset_m, cfg.ramp_m, booked_m)
    path_before = plans.knots(np.asarray(served, dtype=np.float64)[:, :2], offsets_us)
    num_knots = max(1, min(len(path_before), int(round(guard_cfg.horizon_s / 0.5))))
    risk, agent = footprint_risk(plans.knots(shifted[:, :2], offsets_us), maps, num_knots, foot)
    _, agent_before = footprint_risk(path_before, maps, num_knots, foot)
    return shifted if risk < guard_cfg.risk_threshold and agent <= agent_before + AGENT_SLACK else served


def correct_drift(
    state: DriftCorrectionState,
    served: np.ndarray,
    pre_guard: np.ndarray,
    offsets_us: Sequence[int],
    maps: BevMaps | None,
    guard: GuardResult | None,
    guard_changed: bool,
    blocked: bool,
    closure: VehicleClosure | None,
    time_us: int,
    speed_mps: float,
    stops_allowed: bool,
    foot: np.ndarray,
    cfg: DriftCorrectionConfig,
    guard_cfg: SafeguardsConfig,
) -> np.ndarray:
    """
    Books the ramp of an armed scene and moves this replan's plan to the left when the road guard's test allows.

    Args:
        state: the scene's drift-correction state, updated.
        served: the plan after the stops.
        pre_guard: the plan before the road guard.
        offsets_us: the time offset of each pose.
        maps: the BEV maps of this replan, if any.
        guard: the road guard's result, if it ran.
        guard_changed: whether the guard or the rotation cap changed the plan.
        blocked: a stop shortened the plan, or the stops failed.
        closure: the proximity gate's latest closure by a vehicle: its time, the vehicle and the age of the sighting.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        stops_allowed: whether the plan is the moving car's.
        foot: the footprint samples of the road guard.
        cfg: the correction's parameters.
        guard_cfg: the road guard's parameters.

    Returns:
        the moved plan, or served itself.

    Raises:
        Exception: an internal error, after which the correction stays off for the rest of the scene.
    """
    try:
        if state.first_planned_us is None:
            state.first_planned_us = int(time_us)
        speed = float(speed_mps)
        speed_logged = float(f"{speed:.3f}")
        vehicle = _vehicle_beside(closure, time_us)
        if state.armed and not state.finished:
            previous_us, previous_speed = state.previous
            interval_us = int(time_us) - int(previous_us)
            state.booked_m = float(state.booked_m) + 0.5 * (float(previous_speed) + speed) * interval_us / 1e6
            state.previous = (int(time_us), speed)
            state.finished = state.booked_m >= cfg.ramp_m
        if state.watching:
            _watch(state, time_us, speed, speed_logged, pre_guard, stops_allowed, vehicle, cfg)
        if not state.armed or state.finished:
            return served
        at_3s = yaw_and_offset_at_3s(served)
        if at_3s is None:
            raise ValueError(f"a plan of {len(np.asarray(served))} poses has no pose at 3 s")
        clear = maps is not None and guard is not None and guard.clear and not guard_changed
        if blocked or not stops_allowed or speed_logged < cfg.min_speed_mps or not clear or at_3s[0] > cfg.max_yaw_deg:
            return served
        return _moved_on_road(served, offsets_us, maps, float(state.booked_m), foot, cfg, guard_cfg)
    except Exception:
        state.stop()
        raise
