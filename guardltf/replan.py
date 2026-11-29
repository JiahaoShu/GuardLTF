# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The data of one replan that the modules of the decision layer hand to each other."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from guardltf import bev, plans
from guardltf.bev import BevMaps
from guardltf.config import GuardLTFConfig
from guardltf.road_guard import DeadEndEvidence, GuardResult


class StripReading(NamedTuple):
    """What the standstill strip of one BEV map shows; a replan without a map has no reading (None)."""

    # Distance of the lead vehicle from the rear axle in m; None when the strip is free.
    lead_m: float | None


@dataclasses.dataclass
class PlanFacts:
    """What the decision layer read from the planner's output of one replan; the defaults mean "nothing known"."""

    # A BEV map was read and the guard ran on it.
    has_maps: bool = False
    # The readings below were taken; False without a map and after an internal error.
    readings_ok: bool = False
    maps: BevMaps | None = None
    guard: GuardResult | None = None
    # The served plan differs from the planner's driven plan because of the guard or the hand-over rotation cap.
    guard_changed: bool = False
    # Lead vehicle in the strip, in m from the rear axle.
    lead_m: float | None = None
    # Heading change in degrees and largest lateral offset in m of the guarded plan within 3 s.
    shape: tuple[float, float] | None = None
    # A vehicle beside the car as (x, y, probability).
    beside: tuple[float, float, float] | None = None
    # The stop behind a lead or ahead of a crossing road user triggered, and shortened the plan.
    stop_triggered: bool = False
    stop_served: bool = False
    # The drift correction moved the plan, or the braking cap shortened it.
    shifted: bool = False
    capped: bool = False


def read_facts(
    poses_rig: np.ndarray,
    offsets_us: Sequence[int],
    maps: BevMaps,
    guard: GuardResult,
    guard_changed: bool,
    cfg: GuardLTFConfig,
) -> PlanFacts:
    """
    Takes the readings of one replan that has a BEV map.

    Args:
        poses_rig: the guarded plan in the rig frame.
        offsets_us: the time offset of each pose.
        maps: the BEV maps of this replan.
        guard: the road guard's result.
        guard_changed: whether the guard or the hand-over rotation cap changed the plan.
        cfg: the parameters.

    Returns:
        the facts with the lead in the strip, the plan's shape and the vehicle beside the car; the stops are not set.
    """
    strip, pace = cfg.strip, cfg.moving_safety.pace_gain
    facts = PlanFacts(has_maps=True, readings_ok=True, maps=maps, guard=guard, guard_changed=guard_changed)
    facts.lead_m = bev.strip_lead(maps.agent, maps.geometry, strip, strip.end_m - strip.start_m)
    facts.shape = plans.turn_and_offset(poses_rig, offsets_us)
    box = (pace.side_start_m, pace.side_end_m, pace.side_half_width_m)
    facts.beside = bev.vehicle_beside(maps.agent, maps.geometry, strip, *box)
    return facts


@dataclasses.dataclass
class Replan:
    """One replan of one scene: its inputs and what its stages have decided so far."""

    time_us: int
    speed_mps: float
    acceleration_mps2: float
    # The ego pose (x, y, z, yaw) in the local frame, if known.
    pose: Sequence[float] | None
    # The standstill module will decide this replan (judged before the planner ran).
    owned_by_standstill: bool
    # The moving-safety stops may shorten this replan's plan.
    stops_allowed: bool
    # Set by the plan stage; they stay None when the planner did not run.
    refined: bool = False
    facts: PlanFacts | None = None
    standstill_reading: StripReading | None = None
    dead_end: DeadEndEvidence | None = None
