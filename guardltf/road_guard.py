# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The guard on the predicted road: a plan that leaves the road is replaced by the closest plan that stays on it."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from guardltf import plans
from guardltf.bev import BevMaps, footprint_risk
from guardltf.config import SafeguardsConfig

# A candidate may raise the agent probability under the footprint by at most this much.
AGENT_SLACK = 0.1
# Without a candidate on the road, the lowest-risk one is taken if it lowers the risk by at least this much.
BEST_EFFORT_GAIN = 0.2

# Hand-over rotation cap: a guard rotation right after the hand-over that the plan's own heading does not support.
_CAP_WINDOW_US = 1_000_000
_CAP_MIN_SPEED_MPS = 3.5
_CAP_MIN_ROTATION_DEG = 8.0
_CAP_MIN_HEADING_DEG = 1.0
_CAP_ROTATION_RATIO = 2.0
_CAP_LOW_REPLAN_US = 500_000
_CAP_LOW_TOLERANCE_US = 250_000
_CAP_LOW_MIN_SPEED_MPS = 1.5

# Dead-end hold: the guard finds no way back onto the road on consecutive replans of a slow car.
_DEAD_END_RISK = 0.9
_DEAD_END_REPLANS = 3
_DEAD_END_MAX_SPEED_MPS = 2.0
_DEAD_END_ARC_US = 2_000_000
_DEAD_END_MIN_ARC_M = 1.0


@dataclasses.dataclass(frozen=True)
class GuardResult:
    """What the guard did to one plan."""

    # The plan to drive; the checked plan itself when the guard changed nothing.
    poses: np.ndarray
    # Off-road risk of the checked plan when it reaches the threshold; None for a plan on the road.
    risk: float | None = None
    # The kind of the candidate that replaced the plan: "rotate", "straighten" or "shift"; None without one.
    edit: str | None = None
    # The rotation in whole degrees (left is positive) when the edit is a rotation.
    rotation_deg: int = 0

    @property
    def clear(self) -> bool:
        """True when the checked plan stays on the road."""
        return self.risk is None

    @property
    def unresolved(self) -> bool:
        """True when the plan leaves the road and no candidate was accepted."""
        return self.risk is not None and self.edit is None


class _Candidate(NamedTuple):
    """One alternative plan the guard tries, with its deviation cost."""

    cost: float
    edit: str
    value: float

    def apply(self, poses: np.ndarray) -> np.ndarray:
        """The candidate plan for the given plan."""
        if self.edit == "rotate":
            return plans.rotated(poses, self.value)
        if self.edit == "straighten":
            return plans.straightened(poses, self.value)
        return plans.ramped(poses, self.value)

    def result(self, poses: np.ndarray, risk: float) -> GuardResult:
        """The guard's result when this candidate, already applied as poses, is taken."""
        degrees = int(round(math.degrees(self.value))) if self.edit == "rotate" else 0
        return GuardResult(poses, risk, self.edit, degrees)


def _candidates(speed_mps: float, cfg: SafeguardsConfig) -> list[_Candidate]:
    """Rotations of 1 degree steps (fewer at speed), straightened plans and lateral ramps, in the order tried."""
    lateral_deg = math.degrees(math.atan(cfg.lateral_per_second_m / max(speed_mps, 0.5)))
    max_rotation = float(np.clip(lateral_deg, cfg.min_rotation_deg, cfg.max_rotation_deg))
    candidates: list[_Candidate] = []
    for degrees in np.arange(1.0, max_rotation + 1e-6, 1.0):
        for sign in (1.0, -1.0):
            candidates.append(_Candidate(float(degrees / max_rotation), "rotate", math.radians(sign * degrees)))
    for scale in (0.8, 0.6, 0.4):
        candidates.append(_Candidate(1.0 - scale, "straighten", scale))
    for offset in np.arange(0.25, cfg.max_shift_m + 1e-6, 0.25):
        for sign in (1.0, -1.0):
            candidates.append(_Candidate(float(offset / cfg.max_shift_m), "shift", float(sign * offset)))
    return candidates


def guard_plan(
    poses_rig: np.ndarray,
    offsets_us: Sequence[int],
    maps: BevMaps,
    speed_mps: float,
    foot: np.ndarray,
    cfg: SafeguardsConfig,
) -> GuardResult:
    """
    Checks a plan against the predicted road and replaces one that leaves it.

    The replacement is the least deviating candidate that stays on the road over the horizon, else over the near
    horizon, else the lowest-risk candidate if it is clearly better; a candidate never moves the footprint onto
    another road user.

    Args:
        poses_rig: the planned (x, y, yaw) poses in the rig frame.
        offsets_us: the time offset of each pose.
        maps: the BEV maps of this replan.
        speed_mps: the ego speed.
        foot: the footprint samples.
        cfg: the guard's parameters.

    Returns:
        the guard's result; its poses are poses_rig itself when nothing was changed.
    """
    poses = np.asarray(poses_rig, dtype=np.float64)
    path = plans.knots(poses[:, :2], offsets_us)
    num_knots = max(1, min(len(path), int(round(cfg.horizon_s / 0.5))))
    risk, agent = footprint_risk(path, maps, num_knots, foot)
    if risk < cfg.risk_threshold:
        return GuardResult(poses_rig)
    best = lowest = None
    tried = []
    for candidate in _candidates(speed_mps, cfg):
        edited = candidate.apply(poses)
        edited_path = plans.knots(edited[:, :2], offsets_us)
        tried.append((candidate, edited, edited_path))
        edited_risk, edited_agent = footprint_risk(edited_path, maps, num_knots, foot)
        if edited_agent > agent + AGENT_SLACK:
            continue
        if edited_risk < cfg.risk_threshold and (best is None or candidate.cost < best[0].cost):
            best = (candidate, edited)
        if lowest is None or edited_risk < lowest[2]:
            lowest = (candidate, edited, edited_risk)
    if best is not None:
        return best[0].result(best[1], risk)
    near_knots = max(1, min(num_knots, int(round(cfg.near_horizon_s / 0.5))))
    near = None
    for candidate, edited, edited_path in tried:
        near_risk, near_agent = footprint_risk(edited_path, maps, near_knots, foot)
        within = near_agent <= agent + AGENT_SLACK and near_risk < cfg.risk_threshold
        if within and (near is None or candidate.cost < near[0].cost):
            near = (candidate, edited)
    if near is not None:
        return near[0].result(near[1], risk)
    if lowest is not None and lowest[2] <= risk - BEST_EFFORT_GAIN:
        return lowest[0].result(lowest[1], risk)
    return GuardResult(poses_rig, risk)


def handover_rotation_cap(
    guard: GuardResult,
    pre_guard: np.ndarray,
    offsets_us: Sequence[int],
    speed_mps: float,
    guarded_age_us: int,
    cfg: SafeguardsConfig,
) -> np.ndarray | None:
    """
    Cuts a guard rotation right after the hand-over that the plan's own heading does not support.

    Args:
        guard: the guard's result for this replan.
        pre_guard: the plan the guard checked.
        offsets_us: the time offset of each pose.
        speed_mps: the ego speed.
        guarded_age_us: the time since the scene's first guarded replan.
        cfg: the guard's parameters.

    Returns:
        the checked plan rotated by the capped angle, or None when the guard's plan stands.
    """
    rotation = guard.rotation_deg
    if guard.edit != "rotate":
        return None
    heading = plans.yaw_at(pre_guard, offsets_us, _CAP_WINDOW_US)
    if heading is None or not abs(heading) >= _CAP_MIN_HEADING_DEG:
        return None
    if math.copysign(1.0, heading) != math.copysign(1.0, rotation):
        return None
    early = (
        abs(rotation) > _CAP_MIN_ROTATION_DEG
        and 0 <= int(guarded_age_us) <= _CAP_WINDOW_US
        and float(speed_mps) >= _CAP_MIN_SPEED_MPS
        and abs(rotation) >= _CAP_ROTATION_RATIO * abs(heading)
    )
    first_driven = (
        abs(rotation) >= cfg.handover_rotation_low_deg
        and abs(int(guarded_age_us) - _CAP_LOW_REPLAN_US) < _CAP_LOW_TOLERANCE_US
        and float(speed_mps) >= _CAP_LOW_MIN_SPEED_MPS
    )
    if not (early or first_driven):
        return None
    capped = math.copysign(cfg.handover_rotation_cap_deg, rotation)
    return plans.rotated(np.asarray(pre_guard, dtype=np.float64), math.radians(capped))


class Safeguarded(NamedTuple):
    """A plan after the road guard and the hand-over rotation cap."""

    guard: GuardResult
    poses: np.ndarray
    rotation_capped: bool


def safeguard(
    poses_rig: np.ndarray,
    offsets_us: Sequence[int],
    maps: BevMaps,
    speed_mps: float,
    guarded_age_us: int,
    foot: np.ndarray,
    cfg: SafeguardsConfig,
) -> Safeguarded:
    """
    Applies the road guard and then the hand-over rotation cap to one plan.

    Args:
        poses_rig: the planned (x, y, yaw) poses in the rig frame.
        offsets_us: the time offset of each pose.
        maps: the BEV maps of this replan.
        speed_mps: the ego speed.
        guarded_age_us: the time since the scene's first guarded replan.
        foot: the footprint samples.
        cfg: the guard's parameters.

    Returns:
        the guard's result, the plan to drive (poses_rig itself when unchanged) and whether the cap acted.
    """
    guard = guard_plan(poses_rig, offsets_us, maps, speed_mps, foot, cfg)
    capped = handover_rotation_cap(guard, poses_rig, offsets_us, speed_mps, guarded_age_us, cfg)
    return Safeguarded(guard, guard.poses if capped is None else capped, capped is not None)


@dataclasses.dataclass
class DeadEndState:
    """Per-scene memory of the dead-end hold."""

    # Whether each of the last planned replans had an unresolved plan at high risk, oldest first.
    recent: list[bool] = dataclasses.field(default_factory=list)
    holding: bool = False


class DeadEndEvidence(NamedTuple):
    """What one planned replan contributes to the dead-end hold."""

    no_way_out: bool
    trigger: bool


def observe_dead_end(
    state: DeadEndState,
    guard: GuardResult | None,
    poses_rig: np.ndarray,
    offsets_us: Sequence[int],
    speed_mps: float,
) -> DeadEndEvidence:
    """
    Records whether the guard found no way back onto the road on this replan.

    Args:
        state: the scene's dead-end memory, updated.
        guard: the guard's result, or None when it did not run.
        poses_rig: the plan the guard returned.
        offsets_us: the time offset of each pose.
        speed_mps: the ego speed.

    Returns:
        the evidence of this replan; its trigger is set on the third such replan in a row of a slow car whose plan
        still moves.
    """
    # The risk is compared as it is logged, with two decimals.
    no_way_out = guard is not None and guard.unresolved and float(f"{guard.risk:.2f}") >= _DEAD_END_RISK
    arc = plans.arc_at(poses_rig, offsets_us, _DEAD_END_ARC_US) if no_way_out else None
    state.recent = (state.recent + [no_way_out])[-_DEAD_END_REPLANS:]
    trigger = (
        len(state.recent) >= _DEAD_END_REPLANS
        and all(state.recent)
        and arc is not None
        and float(speed_mps) <= _DEAD_END_MAX_SPEED_MPS
        and float(arc) >= _DEAD_END_MIN_ARC_M
    )
    return DeadEndEvidence(no_way_out, trigger)


def dead_end_holds(state: DeadEndState, evidence: DeadEndEvidence) -> bool | None:
    """
    Decides whether the car is held on a replan whose plan is otherwise the planner's.

    Args:
        state: the scene's dead-end memory.
        evidence: the evidence of this replan.

    Returns:
        True to hold, False to release a held car, None when the hold is not concerned.
    """
    if state.holding:
        return evidence.no_way_out
    return True if evidence.trigger else None
