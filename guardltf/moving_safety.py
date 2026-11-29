# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The moving-safety module: the stop behind a lead vehicle and ahead of a road user inside the planned footprint, the
braking cap after a hand-over with hard braking behind a slow lead, and the pace gain on a free, straight road."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from guardltf import plans
from guardltf.bev import BevMaps, footprint_agent_per_knot
from guardltf.config import BrakingCapConfig, LeadStopConfig, PaceGainConfig
from guardltf.plans import LocalPlan
from guardltf.replan import PlanFacts


# ----------------------------------------------------------------------------------------------------- lead stop


# Two strip readings give a closing speed when they are this far apart in time.
_READING_INTERVAL_S = (0.2, 1.5)
# A stop of the low-speed tier is released once the lead has receded by this much.
_HOLD_RELEASE_M = 0.5


@dataclasses.dataclass
class LeadStopState:
    """Per-scene memory of the stops."""

    first_planned_us: int | None = None
    # The previous strip reading (lead distance or None) and its time.
    previous_lead: tuple[float | None, int] | None = None
    # A served stop of the low-speed tier: its time and the lead distance then.
    slow_hold: tuple[int, float | None] | None = None


class StopResult(NamedTuple):
    """The outcome of the stops for one plan."""

    poses: np.ndarray
    triggered: bool
    served: bool


def _closing_stop(
    lead_m: float | None,
    previous: tuple[float | None, int] | None,
    time_us: int,
    speed_mps: float,
    bumper_m: float,
    cfg: LeadStopConfig,
) -> tuple[float, float, float] | None:
    """Closing speed, time to collision and travel limit when the car closes in on the lead too fast."""
    if lead_m is None or previous is None or previous[0] is None:
        return None
    interval_s = (int(time_us) - int(previous[1])) / 1e6
    if not _READING_INTERVAL_S[0] <= interval_s <= _READING_INTERVAL_S[1]:
        return None
    closing = (float(previous[0]) - float(lead_m)) / interval_s
    gap_m = float(lead_m) - bumper_m
    if closing <= 0.0 or closing < cfg.min_closing_mps:
        return None
    slow = gap_m <= cfg.slow_gap_m and speed_mps <= cfg.slow_speed_mps
    time_to_collision = gap_m / closing
    if not time_to_collision < (max(cfg.ttc_s, cfg.slow_ttc_s) if slow else cfg.ttc_s):
        return None
    return closing, time_to_collision, max(0.0, gap_m - cfg.margin_m)


def _held_stop(
    state: LeadStopState,
    time_us: int,
    lead_m: float | None,
    allowed: bool,
    bumper_m: float,
    cfg: LeadStopConfig,
) -> float | None:
    """Travel limit while a low-speed stop is kept; the hold ends with time, without a lead or once it recedes."""
    held_us, held_lead_m = state.slow_hold
    released = int(time_us) - int(held_us) > int(round(float(cfg.slow_hold_s) * 1e6))
    if released or lead_m is None or float(lead_m) - float(held_lead_m) >= _HOLD_RELEASE_M:
        state.slow_hold = None
        return None
    if allowed and float(lead_m) - bumper_m <= cfg.slow_gap_m:
        return max(0.0, float(lead_m) - bumper_m - cfg.margin_m)
    return None


def _crossing_stop(
    poses: np.ndarray,
    offsets_us: Sequence[int],
    maps: BevMaps,
    foot: np.ndarray,
    cfg: LeadStopConfig,
) -> float | None:
    """Travel limit ahead of the first knot whose padded footprint holds a road user."""
    path = plans.knots(poses[:, :2], offsets_us)
    num_knots = min(int(round(cfg.crossing_horizon_s / 0.5)), len(path))
    if num_knots < 1:
        return None
    occupied = np.nonzero(footprint_agent_per_knot(path, maps, num_knots, foot) >= cfg.crossing_probability)[0]
    if occupied.size == 0:
        return None
    knot = int(occupied[0]) + 1
    return max(0.0, plans.arc_at(poses, offsets_us, knot * plans.KNOT_US) - cfg.crossing_margin_m)


def _feasible_limit(limit_m: float, arc_m: float, speed_mps: float, cfg: LeadStopConfig) -> float | None:
    """The limit raised to a feasible stop, or None when the cut would not be worth serving."""
    raised = False
    if cfg.max_deceleration_mps2 > 0.0:
        stopping_m = float(speed_mps) ** 2 / (2.0 * cfg.max_deceleration_mps2)
        if stopping_m > limit_m:
            limit_m, raised = stopping_m, True
    if raised and not limit_m < arc_m:
        return None
    if cfg.min_cut_m > 0.0 and arc_m - limit_m < cfg.min_cut_m:
        return None
    return limit_m if limit_m < arc_m else None


def apply_stops(
    state: LeadStopState,
    poses_rig: np.ndarray,
    offsets_us: Sequence[int],
    maps: BevMaps,
    lead_m: float | None,
    time_us: int,
    speed_mps: float,
    allowed: bool,
    bumper_m: float,
    foot: np.ndarray,
    cfg: LeadStopConfig,
) -> StopResult:
    """
    Shortens a plan that closes in on the lead vehicle or runs into a road user.

    Args:
        state: the scene's memory of the stops, updated.
        poses_rig: the guarded plan in the rig frame.
        offsets_us: the time offset of each pose.
        maps: the BEV maps of this replan.
        lead_m: the lead vehicle in the strip, in m from the rear axle.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        allowed: whether the plan may be shortened on this replan.
        bumper_m: the distance of the front bumper from the rear axle.
        foot: the padded footprint of the crossing check.
        cfg: the parameters.

    Returns:
        the plan (the same object when it is not shortened), whether a stop triggered and whether one was served.
    """
    poses = np.asarray(poses_rig, dtype=np.float64)
    warming_up = cfg.warmup_s > 0.0 and (int(time_us) - int(state.first_planned_us)) / 1e6 < cfg.warmup_s
    previous, state.previous_lead = state.previous_lead, (lead_m, int(time_us))
    limits: list[tuple[float, bool]] = []
    triggered = False
    if allowed and speed_mps >= cfg.min_speed_mps:
        closing = _closing_stop(lead_m, previous, time_us, speed_mps, bumper_m, cfg)
        if closing is not None:
            triggered = True
            implausible = cfg.closing_slack_mps > 0.0 and float(closing[0]) > float(speed_mps) + cfg.closing_slack_mps
            if not warming_up and not implausible:
                limits.append((closing[2], not closing[1] < cfg.ttc_s))
    if state.slow_hold is not None and not limits:
        held = _held_stop(state, time_us, lead_m, allowed, bumper_m, cfg)
        if held is not None:
            triggered = True
            limits.append((held, False))
    if allowed and speed_mps >= cfg.crossing_min_speed_mps:
        crossing = _crossing_stop(poses, offsets_us, maps, foot, cfg)
        if crossing is not None:
            triggered = True
            if not warming_up:
                limits.append((crossing, False))
    serve_m = None
    for limit_m, arms_hold in limits:
        feasible = _feasible_limit(limit_m, plans.length_m(poses), speed_mps, cfg)
        if feasible is None:
            continue
        serve_m = feasible if serve_m is None else min(serve_m, feasible)
        if arms_hold:
            state.slow_hold = (int(time_us), lead_m)
    if serve_m is None:
        return StopResult(poses_rig, triggered, False)
    served = plans.cut_at_arc(poses_rig, serve_m)
    return StopResult(served, triggered, served is not poses_rig)


# --------------------------------------------------------------------------------------------------- braking cap


@dataclasses.dataclass
class BrakingCapState:
    """Per-scene state of the braking cap."""

    # The scene's first replan: its time, the ego speed and the lead in the strip (m from the rear axle).
    first_us: int | None = None
    first_speed_mps: float = 0.0
    first_lead_m: float | None = None
    # Distance travelled since the first replan and the position it was last measured at.
    travel_m: float = 0.0
    position: tuple[float, float] | None = None
    decided: bool = False
    # The travel at which the scene must have stopped; None when the cap is not armed.
    cap_m: float | None = None


def stopping_distance(
    first_speed_mps: float,
    speed_mps: float,
    interval_s: float,
    first_lead_m: float | None,
    lead_m: float | None,
    bumper_m: float,
    cfg: BrakingCapConfig,
) -> float | None:
    """
    Judges the hand-over: hard braking behind a slow lead.

    Args:
        first_speed_mps: the ego speed at the scene's first replan.
        speed_mps: the ego speed at the hand-over replan.
        interval_s: the time between the two.
        first_lead_m: the lead at the first replan, in m from the rear axle.
        lead_m: the lead at the hand-over replan.
        bumper_m: the distance of the front bumper from the rear axle.
        cfg: the cap's parameters.

    Returns:
        the stopping distance at the observed deceleration when the cap arms, else None.
    """
    first, speed, interval = float(first_speed_mps), float(speed_mps), float(interval_s)
    if not (math.isfinite(interval) and interval > 0.0 and math.isfinite(first) and math.isfinite(speed)):
        return None
    deceleration = -(speed - first) / interval
    if not speed >= cfg.min_speed_mps or not deceleration >= cfg.deceleration_mps2:
        return None
    if first_lead_m is None or lead_m is None:
        return None
    stop_m = speed * speed / (2.0 * deceleration)
    lead_speed = ((float(lead_m) - bumper_m) - (float(first_lead_m) - bumper_m)) / interval + 0.5 * (first + speed)
    if not stop_m <= cfg.max_stop_distance_m or not lead_speed <= cfg.max_lead_speed_mps:
        return None
    return stop_m


def _handover_stop(
    state: BrakingCapState,
    time_us: int,
    speed_mps: float,
    lead_m: float | None,
    bumper_m: float,
    cfg: BrakingCapConfig,
) -> float | None:
    """The stopping distance of `stopping_distance` between the scene's first replan and this one."""
    interval_s = (time_us - state.first_us) / 1e6
    return stopping_distance(state.first_speed_mps, speed_mps, interval_s, state.first_lead_m, lead_m, bumper_m, cfg)


def will_arm(
    state: BrakingCapState,
    time_us: int,
    speed_mps: float,
    lead_m: float | None,
    bumper_m: float,
    cfg: BrakingCapConfig,
) -> bool:
    """
    Tells whether the cap is armed or is about to arm on this replan of a scene the standstill module does not own.

    Args:
        state: the scene's cap state.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        lead_m: the lead in the strip on this replan.
        bumper_m: the distance of the front bumper from the rear axle.
        cfg: the cap's parameters.

    Returns:
        True for an armed scene and for a hand-over replan on which the cap will arm.
    """
    if state.first_us is None:
        return False
    if state.decided:
        return state.cap_m is not None
    if time_us - state.first_us < 500000.0:
        return False
    return _handover_stop(state, time_us, speed_mps, lead_m, bumper_m, cfg) is not None


def travel_left(
    state: BrakingCapState,
    time_us: int,
    speed_mps: float,
    pose: Sequence[float] | None,
    lead_m: float | None,
    owned_by_standstill: bool,
    bumper_m: float,
    cfg: BrakingCapConfig,
) -> float | None:
    """
    Advances the cap by one replan: books the travel, judges the hand-over and reports the travel that is left.

    Args:
        state: the scene's cap state, updated.
        time_us: the time of the replan.
        speed_mps: the ego speed.
        pose: the ego pose (x, y, z, yaw), if known.
        lead_m: the lead in the strip on this replan.
        owned_by_standstill: the scene was held or released by the standstill module; it is never capped.
        bumper_m: the distance of the front bumper from the rear axle.
        cfg: the cap's parameters.

    Returns:
        the travel left under the cap in m (it may be negative), or None when the scene is not capped.
    """
    position = None if pose is None else (float(pose[0]), float(pose[1]))
    if state.first_us is None:
        state.first_us, state.first_speed_mps, state.first_lead_m = time_us, float(speed_mps), lead_m
        state.position = position
        return None
    if state.decided and state.cap_m is None:
        return None
    if position is not None:
        if state.position is not None:
            state.travel_m += math.hypot(position[0] - state.position[0], position[1] - state.position[1])
        state.position = position
    if not state.decided:
        if time_us - state.first_us < 500000.0:
            return None
        state.decided = True
        stop_m = _handover_stop(state, time_us, speed_mps, lead_m, bumper_m, cfg)
        if stop_m is not None and not owned_by_standstill:
            state.cap_m = state.travel_m + stop_m + cfg.margin_m
    return None if state.cap_m is None else state.cap_m - state.travel_m


def capped_plan(
    plan: LocalPlan | None,
    left_m: float,
    speed_mps: float,
    pose: Sequence[float] | None,
    offsets_us: Sequence[int],
) -> LocalPlan | None:
    """
    Cuts a plan at the travel left under the cap.

    Args:
        plan: the plan about to be served, or None when the driver made none.
        left_m: the travel left under the cap.
        speed_mps: the ego speed.
        pose: the ego pose (x, y, z, yaw), if known.
        offsets_us: the planner's trajectory offsets, for a plan made here.

    Returns:
        the shortened plan (a straight plan up to the cap when there was none), or None when nothing is to be cut.
    """
    if plan is None:
        if pose is None:
            return None
        times = plans.plan_times_s(offsets_us)
        speed = float(speed_mps) if float(speed_mps) > 0.0 else 0.0
        return LocalPlan(times, *plans.creep(times, pose, pose, max(left_m, 0.0), speed))
    start_xy = plan.positions_xy[0] if pose is None else (pose[0], pose[1])
    start_yaw = plan.yaws[0] if pose is None else pose[3]
    cut = plans.cut_at_travel(plan.positions_xy, plan.yaws, start_xy, start_yaw, left_m)
    return None if cut is None else LocalPlan(plan.times_s, *cut)


# ----------------------------------------------------------------------------------------------------- pace gain


def gain_applies(facts: PlanFacts | None, speed_mps: float, cfg: PaceGainConfig) -> bool:
    """
    Tests whether the pace gain applies to a replan that serves the planner's plan unchanged.

    Args:
        facts: what the plan stage read on this replan, if it ran.
        speed_mps: the ego speed.
        cfg: the gain's parameters.

    Returns:
        True on a straight plan that no module touched, without a vehicle in the strip or beside the car, within
        the speed range.
    """
    if facts is None or not facts.readings_ok or not facts.has_maps:
        return False
    if facts.stop_served or facts.capped or facts.shifted or not facts.guard.clear or facts.guard_changed:
        return False
    speed = float(speed_mps)
    if not speed >= cfg.min_speed_mps or not speed < cfg.max_speed_mps:
        return False
    if facts.lead_m is not None or facts.beside is not None:
        return False
    return facts.shape[0] <= cfg.max_turn_deg and facts.shape[1] <= cfg.max_lateral_m


def faster_times(times_s: np.ndarray, gain: float) -> np.ndarray:
    """The sample times of a plan driven faster by the gain: the same path in less time."""
    return np.asarray(times_s, dtype=np.float64) / gain
