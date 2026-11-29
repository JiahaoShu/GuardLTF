# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The standstill module: a car that stands at the end of the hand-over is held, released behind a departing lead and
allowed a short creep on a road that is confirmed to be free; a car that accelerates at the hand-over is launched."""

from __future__ import annotations

import dataclasses
import enum
import math
from collections.abc import Sequence

import numpy as np

from guardltf import plans
from guardltf.bev import BevMaps, footprint_cells
from guardltf.config import GuardLTFConfig, StandstillConfig
from guardltf.plans import LocalPlan
from guardltf.replan import PlanFacts, StripReading


# --------------------------------------------------------------------------------------- hold, release and creep


@dataclasses.dataclass
class FollowState:
    """The follow launch behind a near lead after a release."""

    active: bool
    handover_lead_m: float | None


@dataclasses.dataclass
class StandstillState:
    """Per-scene state of the standstill module and of the launches that start at the hand-over."""

    first_replan_us: int
    # The first known ego pose (x, y, z, yaw); creeps are anchored at it.
    origin: tuple[float, ...] | None = None
    # Set once the hand-over has been judged.
    decided: bool = False
    holding: bool = False
    was_held: bool = False
    # The lead at the hand-over, and the previous reading with its time (to measure how fast the lead recedes).
    handover_lead_m: float | None = None
    previous_lead: tuple[float | None, int] | None = None
    # A release: its time and its cause, "acceleration" at the hand-over or "lead" for a lead that moved away.
    released_us: int | None = None
    release: str | None = None
    # The hand-over of a car that accelerates (standing or rolling): its time, acceleration and launch acceleration.
    handover_us: int | None = None
    handover_acceleration_mps2: float | None = None
    launch_acceleration_mps2: float | None = None
    rolling: bool = False
    launch_ended: bool = False
    floor_cleared: bool = False
    follow: FollowState | None = None
    # Free-space creep: the strip reading and the travel at the hand-over, and whether the creep was ever granted.
    handover_recorded: bool = False
    handover_reading: StripReading | None = None
    handover_travel_m: float | None = None
    creep_granted: bool = False


def _owns_decided(state: StandstillState, time_us: int, pose: Sequence[float] | None, cfg: StandstillConfig) -> bool:
    """Whether the module decides this replan of a scene whose hand-over has been judged."""
    if state.holding:
        return True
    if state.released_us is None:
        return False
    if state.release == "acceleration" and (time_us - state.handover_us) / 1e6 < cfg.launch.window_s:
        return True
    return bool(
        not state.floor_cleared
        and (time_us - state.released_us) / 1e6 >= cfg.floor_s
        and state.origin is not None
        and pose is not None
        and plans.distance_ahead(state.origin, pose) < cfg.floor_m
    )


def owns_replan(
    state: StandstillState | None,
    time_us: int,
    speed_mps: float,
    pose: Sequence[float] | None,
    cfg: StandstillConfig,
) -> bool:
    """
    Predicts, before the planner runs, whether the standstill module will decide this replan.

    Args:
        state: the scene's standstill state, or None before its first replan.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        pose: the ego pose (x, y, z, yaw), if known.
        cfg: the module's parameters.

    Returns:
        True for a held car, a standing car at the hand-over, the launch window of an accelerating hand-over and a
        replan on which the release floor serves its creep.
    """
    if state is None:
        return False
    if not state.decided:
        return time_us - state.first_replan_us >= cfg.handover_s * 1e6 and float(speed_mps) < cfg.standstill_speed_mps
    return _owns_decided(state, time_us, pose, cfg)


def leaves_replan(
    state: StandstillState | None,
    time_us: int,
    speed_mps: float,
    pose: Sequence[float] | None,
    cfg: StandstillConfig,
) -> bool:
    """
    Predicts, before the planner runs, whether this replan's plan is the moving car's, which may be shortened.

    Args:
        state: the scene's standstill state, or None before its first replan.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        pose: the ego pose (x, y, z, yaw), if known.
        cfg: the module's parameters.

    Returns:
        the opposite of `owns_replan`, except that a speed that is not a number satisfies neither at the hand-over.
    """
    if state is None:
        return True
    if not state.decided:
        return time_us - state.first_replan_us < cfg.handover_s * 1e6 or float(speed_mps) >= cfg.standstill_speed_mps
    return not _owns_decided(state, time_us, pose, cfg)


def compensated(
    state: StandstillState,
    reading: StripReading | None,
    pose: Sequence[float] | None,
    cfg: StandstillConfig,
) -> StripReading | None:
    """
    Adds the distance a held car has crept to the distance of a far lead, so that only the lead's own motion counts.

    Args:
        state: the scene's standstill state.
        reading: the latest strip reading.
        pose: the ego pose.
        cfg: the module's parameters.

    Returns:
        the reading in the frame of the hand-over for a held car behind a far lead, else the reading itself.
    """
    if reading is None or reading.lead_m is None or pose is None or not state.holding:
        return reading
    lead, travel = state.handover_lead_m, state.handover_travel_m
    if lead is None or not lead >= cfg.far_lead_m or travel is None or state.origin is None:
        return reading
    return StripReading(float(reading.lead_m) + (plans.distance_ahead(state.origin, pose) - float(travel)))


def _judge_handover(
    state: StandstillState,
    time_us: int,
    speed_mps: float,
    acceleration_mps2: float,
    reading: StripReading | None,
    cfg: StandstillConfig,
) -> None:
    """Holds a car that stands at the end of the hand-over, unless it accelerates."""
    state.decided = True
    if not speed_mps < cfg.standstill_speed_mps:
        return
    if acceleration_mps2 > cfg.release_acceleration_mps2:
        state.released_us, state.release = time_us, "acceleration"
        state.handover_us, state.handover_acceleration_mps2 = time_us, float(acceleration_mps2)
        return
    state.holding = state.was_held = True
    state.handover_lead_m = None if reading is None else reading.lead_m


def _lead_departed(state: StandstillState, time_us: int, reading: StripReading | None, cfg: StandstillConfig) -> bool:
    """Whether the lead of the hand-over has receded far and fast enough; also remembers this reading."""
    lead = None if reading is None else reading.lead_m
    previous = state.previous_lead
    rate = None
    if previous is not None and lead is not None and previous[0] is not None and time_us > previous[1]:
        rate = (lead - previous[0]) / ((time_us - previous[1]) / 1e6)
    state.previous_lead = (lead, time_us)
    if state.handover_lead_m is None or lead is None:
        return False
    near = state.handover_lead_m <= cfg.near_lead_m
    recede_m = cfg.near_recede_m if near else cfg.far_recede_m
    rate_mps = cfg.near_recede_rate_mps if near else cfg.far_recede_rate_mps
    rate_ok = rate_mps <= 0.0 or (rate is not None and rate >= rate_mps)
    return bool(lead - state.handover_lead_m >= recede_m and rate_ok)


def hold_step(
    state: StandstillState,
    time_us: int,
    speed_mps: float,
    acceleration_mps2: float,
    pose: Sequence[float] | None,
    plan: LocalPlan | None,
    reading: StripReading | None,
    cfg: StandstillConfig,
) -> bool:
    """
    Advances the hold of one scene by one replan: judges the hand-over and releases a held car.

    Args:
        state: the scene's standstill state, updated.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        acceleration_mps2: the ego acceleration.
        pose: the ego pose (x, y, z, yaw), if known.
        plan: the planner's plan of this replan, if it planned.
        reading: the latest strip reading of the scene.
        cfg: the module's parameters.

    Returns:
        True when the car is held on this replan and creeps.
    """
    if state.origin is None and pose is not None:
        state.origin = tuple(float(value) for value in pose)
    if not state.decided:
        if time_us - state.first_replan_us < cfg.handover_s * 1e6:
            return False
        _judge_handover(state, time_us, speed_mps, acceleration_mps2, reading, cfg)
    if state.holding and plan is not None:
        planned = plans.acceleration(plan, speed_mps, cfg.acceleration_window_s)
        if _lead_departed(state, time_us, reading, cfg) and planned > cfg.release_acceleration_mps2:
            state.holding = False
            state.released_us, state.release = time_us, "lead"
    return state.holding and pose is not None


def record_handover(state: StandstillState, reading_now: StripReading | None, pose: Sequence[float] | None) -> None:
    """Remembers, on the replan that starts a hold, this replan's own strip reading and the travel so far."""
    if not state.was_held or state.handover_recorded:
        return
    state.handover_recorded = True
    state.handover_reading = reading_now
    if state.origin is not None and pose is not None:
        state.handover_travel_m = plans.distance_ahead(state.origin, pose)


def follow_launch(
    state: StandstillState,
    time_us: int,
    speed_mps: float,
    pose: Sequence[float] | None,
    plan: LocalPlan | None,
    reading: StripReading | None,
    stop_served: bool,
    cfg: StandstillConfig,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    After a release behind a near lead, accelerates along the planner's path while the headway to the lead allows.

    Args:
        state: the scene's standstill state; the release was caused by the lead.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        pose: the ego pose, if known.
        plan: the planner's plan of this replan, if it planned.
        reading: the latest strip reading of the scene.
        stop_served: whether the moving-safety module shortened this replan's plan.
        cfg: the module's parameters.

    Returns:
        the positions and yaws of the follow launch, or None to keep the planner's plan.
    """
    if state.follow is None:
        release_s = (int(state.released_us) - int(state.first_replan_us)) / 1e6
        lead = state.handover_lead_m
        near = cfg.near_lead_m > 0.0 and lead is not None and lead <= cfg.near_lead_m
        state.follow = FollowState(bool(near and release_s <= cfg.follow_latest_release_s + 1e-9), lead)
    follow = state.follow
    if not follow.active:
        return None
    if reading is None or reading.lead_m is None:
        follow.active = False
        return None
    speed = float(speed_mps)
    room = float(reading.lead_m) - (float(follow.handover_lead_m) + cfg.follow_headway_s * speed)
    if plan is None or pose is None or stop_served:
        return None
    if not room > cfg.follow_margin_m or not speed < cfg.follow_max_speed_mps:
        return None
    profile = (speed, cfg.follow_acceleration_mps2, cfg.follow_max_speed_mps)
    launched = plans.follow_path(plan, *profile)
    if launched is None or plans.launch_lags(plan, *profile, cfg.acceleration_window_s):
        return None
    return launched


def floor_serves(state: StandstillState, time_us: int, pose: Sequence[float] | None, cfg: StandstillConfig) -> bool:
    """
    Tests whether a released car that has hardly moved is served the creep on this replan.

    Args:
        state: the scene's standstill state of a released car, updated once the car has cleared the floor.
        time_us: the time of the replan.
        pose: the ego pose, if known.
        cfg: the module's parameters.

    Returns:
        True when the car is still within floor_m of its first pose floor_s after the release.
    """
    if state.floor_cleared or state.origin is None or pose is None:
        return False
    if plans.distance_ahead(state.origin, pose) >= cfg.floor_m:
        state.floor_cleared = True
        return False
    return (time_us - state.released_us) / 1e6 >= cfg.floor_s


def creep_gate_open(handover: StripReading | None, now: StripReading | None, far_lead_m: float) -> bool:
    """
    Tests whether the strip allows the free-space creep.

    Args:
        handover: the strip reading of the replan that started the hold.
        now: this replan's own strip reading.
        far_lead_m: the distance from which a lead does not block the creep.

    Returns:
        True when both readings exist and show no lead or, for a far lead at the hand-over, only a far one.
    """
    if handover is None or now is None:
        return False
    if handover.lead_m is None:
        return now.lead_m is None
    if not handover.lead_m >= far_lead_m:
        return False
    return now.lead_m is None or bool(now.lead_m >= far_lead_m)


def creep_target(state: StandstillState, free: bool, crept_m: float, cfg: StandstillConfig) -> tuple[float, float]:
    """
    Sets the creep of a held car for one replan.

    Args:
        state: the scene's standstill state; a granted free-space creep is remembered.
        free: whether the strip and the detector grant the free-space creep on this replan.
        crept_m: how far the car has crept from its first pose.
        cfg: the module's parameters.

    Returns:
        the distance from the first pose the creep may reach and its speed; after a grant the car is never asked back.
    """
    if free:
        state.creep_granted = True
        return max(float(cfg.free_creep_m), float(crept_m)), float(cfg.free_creep_speed_mps)
    if state.creep_granted:
        return max(float(cfg.creep_m), float(crept_m)), float(cfg.creep_speed_mps)
    return float(cfg.creep_m), float(cfg.creep_speed_mps)


# -------------------------------------------------------------------------------------------------------- launch


class LaunchWindow(enum.Enum):
    """The launch window a replan lies in."""

    STANDING = "standing"
    ROLLING = "rolling"


class LaunchOutcome(enum.Enum):
    """What the launch decides for one replan."""

    # The launch plan is served.
    LAUNCH = "launch"
    # The planner's plan is served as it is.
    PLANNER = "planner"
    # The launch does not act; the modules after it decide.
    PASS = "pass"


def judge_rolling_start(
    state: StandstillState,
    time_us: int,
    speed_mps: float,
    acceleration_mps2: float,
    cfg: GuardLTFConfig,
) -> None:
    """
    Marks, at the hand-over, a slowly rolling car that accelerates as eligible for the launch.

    Args:
        state: the scene's standstill state, whose hand-over has just been judged.
        time_us: the time of the hand-over replan.
        speed_mps: the ego speed.
        acceleration_mps2: the ego acceleration.
        cfg: the parameters.
    """
    rolling = cfg.moving_safety.rolling_launch
    if state.was_held or state.released_us is not None:
        return
    if not float(speed_mps) < rolling.max_speed_mps or not float(acceleration_mps2) >= rolling.min_acceleration_mps2:
        return
    state.rolling = True
    state.handover_us, state.handover_acceleration_mps2 = time_us, float(acceleration_mps2)


def launch_window(state: StandstillState, time_us: int, cfg: GuardLTFConfig) -> LaunchWindow | None:
    """
    Names the launch window of a replan.

    Args:
        state: the scene's standstill state.
        time_us: the time of the replan.
        cfg: the parameters.

    Returns:
        the window within window_s after an accelerating hand-over, standing or rolling, else None.
    """
    if state.handover_us is None or not (time_us - state.handover_us) / 1e6 < cfg.standstill.launch.window_s:
        return None
    if state.release == "acceleration":
        return LaunchWindow.STANDING
    return LaunchWindow.ROLLING if state.rolling else None


def stays_on_road(
    plan_times_s: np.ndarray,
    positions_xy: np.ndarray,
    pose: Sequence[float],
    maps: BevMaps | None,
    foot: np.ndarray,
    horizon_s: float,
    risk_threshold: float,
) -> bool:
    """
    Applies the road guard's test to a launch plan.

    Args:
        plan_times_s: the sample times of the launch plan.
        positions_xy: its positions in the local frame.
        pose: the ego pose (x, y, z, yaw) the plan starts from.
        maps: this replan's BEV maps, if any.
        foot: the footprint samples.
        horizon_s: the leading part of the plan to test, at its 0.5 s knots.
        risk_threshold: the off-road probability from which a knot leaves the road.

    Returns:
        True when the footprint at every knot lies on the map and below the threshold; False without a map.
    """
    if maps is None:
        return False
    times = np.asarray(plan_times_s, dtype=np.float64)
    positions = np.asarray(positions_xy, dtype=np.float64)[:, :2]
    num_knots = int(math.floor(min(float(horizon_s), float(times[-1])) / 0.5 + 1e-9))
    if num_knots < 1:
        return False
    knot_times = 0.5 * np.arange(1, num_knots + 1, dtype=np.float64)
    dx = np.interp(knot_times, times, positions[:, 0]) - float(pose[0])
    dy = np.interp(knot_times, times, positions[:, 1]) - float(pose[1])
    cos, sin = math.cos(float(pose[3])), math.sin(float(pose[3]))
    knots = np.stack([dx * cos + dy * sin, dy * cos - dx * sin], -1)
    if not np.all(np.isfinite(knots)):
        return False
    row, col, inside = footprint_cells(knots, foot, maps.geometry, maps.offroad.shape)
    for knot in range(num_knots):
        on_map = inside[knot]
        if not on_map.any():
            return False
        risk = np.asarray(maps.offroad[row[knot][on_map], col[knot][on_map]], dtype=np.float64).max()
        if not float(risk) < risk_threshold:
            return False
    return True


def _strip_clear(facts: PlanFacts, cfg: GuardLTFConfig) -> bool:
    """Whether the strip is free of vehicles for clear_m ahead of the bumper; a replan without a map passes."""
    if not facts.has_maps:
        return True
    if not facts.readings_ok:
        return False
    return facts.lead_m is None or float(facts.lead_m) - cfg.strip.start_m >= cfg.standstill.launch.clear_m


def _is_straight(shape: tuple[float, float], cfg: GuardLTFConfig) -> bool:
    """Whether a plan's turn and lateral offset within 3 s are within the pace gain's limits."""
    pace = cfg.moving_safety.pace_gain
    return shape[0] <= pace.max_turn_deg and shape[1] <= pace.max_lateral_m


def attempt_launch(
    state: StandstillState,
    plan: LocalPlan,
    pose: Sequence[float],
    speed_mps: float,
    facts: PlanFacts,
    foot: np.ndarray,
    cfg: GuardLTFConfig,
) -> tuple[LaunchOutcome, tuple[np.ndarray, np.ndarray] | None]:
    """
    Decides the launch on a replan inside a launch window.

    The launch serves v(t) = min(max speed, v + a t) along the planner's path while the planner's own plan does not
    accelerate and the strip is clear; never once the car has reached the top speed, and never slower than the
    planner's plan. A rolling start launches only on a straight plan, without a vehicle nearby, on the predicted road.

    Args:
        state: the scene's standstill state.
        plan: the planner's plan of this replan.
        pose: the ego pose (x, y, z, yaw).
        speed_mps: the ego speed.
        facts: what the plan stage read on this replan.
        foot: the footprint samples of the road test.
        cfg: the parameters.

    Returns:
        the outcome and, for a launch, the positions and yaws of the launch plan.
    """
    launch_cfg, rolling_cfg, standstill = cfg.standstill.launch, cfg.moving_safety.rolling_launch, cfg.standstill
    if state.launch_acceleration_mps2 is None:
        limits = (launch_cfg.min_acceleration_mps2, launch_cfg.max_acceleration_mps2)
        state.launch_acceleration_mps2 = float(np.clip(state.handover_acceleration_mps2, *limits))
    planned = plans.acceleration(plan, speed_mps, standstill.acceleration_window_s)
    if not planned < standstill.release_acceleration_mps2 or not _strip_clear(facts, cfg):
        return LaunchOutcome.PASS, None
    profile = (speed_mps, state.launch_acceleration_mps2, launch_cfg.max_speed_mps)
    if state.launch_ended or speed_mps >= launch_cfg.max_speed_mps:
        state.launch_ended = True
        return LaunchOutcome.PLANNER, None
    if plans.launch_lags(plan, *profile, standstill.acceleration_window_s):
        return LaunchOutcome.PLANNER, None
    rolling = state.released_us is None and state.rolling
    if rolling and facts.shape is not None and not _is_straight(facts.shape, cfg):
        return LaunchOutcome.PLANNER, None
    if rolling and facts.lead_m is not None and float(facts.lead_m) < rolling_cfg.lead_clear_m:
        return LaunchOutcome.PLANNER, None
    launched = plans.launch(plan, float(pose[3]), *profile, launch_cfg.overrun_m)
    if rolling and not stays_on_road(
        plan.times_s, launched[0], pose, facts.maps, foot, rolling_cfg.road_horizon_s, cfg.safeguards.risk_threshold
    ):
        return LaunchOutcome.PLANNER, None
    return LaunchOutcome.LAUNCH, launched
