# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Tests of the driver: its functions replay the outputs of the submitted driver, and the main mechanisms of the
decision layer act on small synthetic inputs as the report describes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from guardltf import bev, decoder_gate, moving_safety, plans, road_guard, standstill, targeted_checks
from guardltf.bev import BevGeometry, BevMaps
from guardltf.config import GuardLTFConfig, config_from_dict, load_config
from guardltf.plans import LocalPlan
from guardltf.replan import PlanFacts, StripReading
from guardltf.road_guard import GuardResult
from guardltf.standstill import StandstillState

ROOT = Path(__file__).resolve().parents[1]
CFG = GuardLTFConfig()
# The 64 trajectory offsets of the LTF planner: 0.1 s to 6.4 s.
OFFSETS_US = [100_000 * (index + 1) for index in range(64)]
TIMES = plans.plan_times_s(OFFSETS_US)
POSE = (0.0, 0.0, 0.0, 0.0)
# A coarse raster: x from 0 to 48 m, y from -16 to 16 m, 2 cells per metre.
GEOMETRY = BevGeometry(pixels_per_meter=2.0, min_x=0.0, min_y=-16.0, height=64, width=96)
_X, _Y = np.meshgrid((np.arange(96) + 0.5) / 2.0, (np.arange(64) + 0.5) / 2.0 - 16.0)


def arc_plan(speed_mps: float, curvature: float = 0.0, acceleration_mps2: float = 0.0) -> np.ndarray:
    """A plan (64, 3) of constant curvature in the rig frame, sampled every 0.1 s."""
    times = np.arange(1, 65) * 0.1
    speed = np.clip(speed_mps + acceleration_mps2 * times, 0.0, None)
    yaw = curvature * np.cumsum(speed * 0.1)
    return np.stack([np.cumsum(speed * 0.1 * np.cos(yaw)), np.cumsum(speed * 0.1 * np.sin(yaw)), yaw], -1)


def lane(left_m: float, right_m: float) -> np.ndarray:
    """An off-road map: 0.95 outside the lane -right_m <= y <= left_m, 0.03 inside."""
    return np.where((_Y > left_m) | (_Y < -right_m), 0.95, 0.03).astype(np.float32)


def vehicle(x0: float, x1: float, y0: float, y1: float, probability: float = 0.9) -> np.ndarray:
    """An agent map with one box of the given probability on a background of 0.01."""
    inside = (_X >= x0) & (_X <= x1) & (_Y >= y0) & (_Y <= y1)
    return np.where(inside, probability, 0.01).astype(np.float32)


def maps(offroad: np.ndarray | None = None, agent: np.ndarray | None = None) -> BevMaps:
    """BEV maps on the test raster; an open road without road users by default."""
    offroad = lane(30.0, 30.0) if offroad is None else offroad
    return BevMaps(offroad, vehicle(0, 0, 99, 99) if agent is None else agent, GEOMETRY)


def local_plan(speed_mps: float, acceleration_mps2: float = 0.0) -> LocalPlan:
    """A straight plan from the origin of the local frame."""
    poses = arc_plan(speed_mps, 0.0, acceleration_mps2)
    return LocalPlan(TIMES, np.vstack([[[0.0, 0.0]], poses[:, :2]]), np.concatenate([[0.0], poses[:, 2]]))


def held_start(lead_m: float | None) -> StandstillState:
    """A scene that stood at its hand-over behind the given lead."""
    state = StandstillState(first_replan_us=0)
    assert not standstill.hold_step(state, 0, 0.0, 0.0, POSE, local_plan(0.0), StripReading(lead_m), CFG.standstill)
    assert standstill.hold_step(state, 500_000, 0.0, 0.0, POSE, local_plan(0.0), StripReading(lead_m), CFG.standstill)
    return state


def test_config_file_states_the_submitted_values() -> None:
    assert load_config(ROOT / "configs" / "guardltf.yaml") == CFG
    strip = CFG.strip
    assert (strip.start_m, strip.end_m, strip.standstill_end_m, strip.half_width_m) == (4.0, 30.0, 24.0, 1.2)
    assert (CFG.decoder_gate.speed_gate_mps, CFG.decoder_gate.proximity_hold_s) == (10.0, 2.0)
    assert (CFG.moving_safety.lead_stop.ttc_s, CFG.moving_safety.lead_stop.margin_m) == (1.5, 3.0)
    assert (CFG.moving_safety.braking_cap.margin_m, CFG.moving_safety.pace_gain.gain) == (4.0, 1.03)
    assert (CFG.standstill.creep_m, CFG.standstill.free_creep_m, CFG.standstill.far_lead_m) == (1.0, 3.5, 12.5)
    assert (CFG.detector.free_distance_m, CFG.detector.logit_threshold) == (8.0, 3.5)
    changed = config_from_dict({"strip": {"end_m": 28}, "standstill": {"launch": {"window_s": 4.0}}})
    assert changed.strip.end_m == 28.0 and changed.standstill.launch.window_s == 4.0 and changed.strip.start_m == 4.0
    try:
        config_from_dict({"strip": {"length_m": 1.0}})
    except ValueError:
        return
    raise AssertionError("an unknown key was accepted")


def test_functions_replay_the_submitted_driver() -> None:
    data = np.load(ROOT / "tests" / "data" / "driver_golden.npz")
    agent, curve = data["agent"], data["corridor_plan"]
    assert bev.strip_lead(agent, GEOMETRY, CFG.strip, 26.0) == float(data["strip_lead_moving"])
    assert bev.strip_lead(agent, GEOMETRY, CFG.strip, 9.0) is None and np.isnan(data["strip_lead_far_only"])
    assert np.array_equal(bev.vehicle_beside(agent, GEOMETRY, CFG.strip, -5.0, 20.0, 3.5), data["beside"])
    lines = decoder_gate.centre_lines(curve, -2.0, 25.0)
    assert np.array_equal(decoder_gate.first_vehicle(agent, GEOMETRY, lines, 2.0, 0.5), data["corridor_vehicle"])
    assert np.array_equal(plans.knots(curve[:, :2], OFFSETS_US), data["knots"])
    assert np.array_equal(plans.cut_at_arc(curve, 7.0), data["cut_at_arc_7m"])
    assert np.array_equal(plans.place_on_path(curve, data["path"]), data["on_path"])
    plan, yaw = LocalPlan(data["times"], data["positions"], data["yaws"]), float(data["pose"][3])
    launched = plans.launch(plan, yaw, 1.0, 1.2, 4.0, 2.0)
    assert np.array_equal(launched[0], data["launch_positions"]) and np.array_equal(launched[1], data["launch_yaws"])
    followed = plans.follow_path(plan, 1.0, 1.5, 5.0)
    assert np.array_equal(followed[0], data["follow_positions"]) and np.array_equal(followed[1], data["follow_yaws"])
    cut = plans.cut_at_travel(plan.positions_xy, plan.yaws, data["pose"][:2], yaw, 4.0)
    assert np.array_equal(cut[0], data["cut_positions"]) and np.array_equal(cut[1], data["cut_yaws"])
    assert plans.acceleration(plan, 1.0, 2.0) == float(data["plan_acceleration"])
    assert np.array_equal(targeted_checks.close_up_distance(TIMES, 0.4, 1.0, 2.5), data["close_up_distance"])
    assert np.array_equal(targeted_checks.shifted_left(curve, 0.3, 10.0, 2.5)[0], data["shifted_left"])
    kinds = {"clear": None, "none": None, "rot": "rotate", "straighten": "straighten", "shift": "shift"}
    for case in range(int(data["guard_count"])):
        read = BevMaps(data[f"guard{case}_offroad"], data[f"guard{case}_agent"], GEOMETRY)
        poses, speed = data[f"guard{case}_poses"], float(data[f"guard{case}_speed"])
        result = road_guard.guard_plan(poses, OFFSETS_US, read, speed, bev.footprint(), CFG.safeguards)
        kind = str(data[f"guard{case}_kind"])
        assert np.array_equal(result.poses, data[f"guard{case}_out"]) and result.edit == kinds[kind], case
        assert result.clear == (kind == "clear") and result.unresolved == (kind == "none"), case


def test_decoder_gate_opens_after_a_clear_scan_and_closes_beside_a_vehicle() -> None:
    cfg, state = CFG.decoder_gate, decoder_gate.DecoderGateState()
    plan = arc_plan(5.0)
    assert decoder_gate.choose(state, 0, 5.0, False, cfg) is decoder_gate.Choice.NOMINAL
    decoder_gate.observe_plan(state, 0, plan, plan, OFFSETS_US, maps(), False, cfg)
    assert decoder_gate.choose(state, 500_000, 5.0, False, cfg) is decoder_gate.Choice.CHECK_REFINED
    decoder_gate.observe_plan(state, 500_000, plan, plan, OFFSETS_US, maps(), False, cfg)
    assert decoder_gate.choose(state, 1_000_000, 5.0, False, cfg) is decoder_gate.Choice.REFINED
    beside = maps(agent=vehicle(12.0, 16.0, 1.0, 3.0))
    decoder_gate.observe_plan(state, 1_000_000, plan, plan, OFFSETS_US, beside, False, cfg)
    assert decoder_gate.choose(state, 1_500_000, 5.0, False, cfg) is decoder_gate.Choice.NOMINAL
    assert state.vehicle_closure[0] == 1_500_000 and state.vehicle_closure[2] == 0.5
    for time_us in (2_000_000, 2_500_000, 3_000_000):
        decoder_gate.observe_plan(state, time_us - 500_000, plan, plan, OFFSETS_US, maps(), False, cfg)
        assert decoder_gate.choose(state, time_us, 5.0, False, cfg) is decoder_gate.Choice.NOMINAL
    decoder_gate.observe_plan(state, 3_000_000, plan, plan, OFFSETS_US, maps(), False, cfg)
    assert decoder_gate.choose(state, 3_500_000, 5.0, False, cfg) is decoder_gate.Choice.REFINED
    decoder_gate.observe_plan(state, 3_500_000, plan, plan, OFFSETS_US, maps(), False, cfg)
    assert decoder_gate.choose(state, 4_000_000, 10.0, False, cfg) is decoder_gate.Choice.NOMINAL
    decoder_gate.observe_plan(state, 4_000_000, plan, plan, OFFSETS_US, maps(), False, cfg)
    assert decoder_gate.choose(state, 4_500_000, 5.0, True, cfg) is decoder_gate.Choice.NOMINAL
    decoder_gate.observe_plan(state, 4_500_000, plan, plan, OFFSETS_US, None, False, cfg)
    assert decoder_gate.choose(state, 5_000_000, 5.0, False, cfg) is decoder_gate.Choice.NOMINAL


def test_decoder_gate_checks_the_refined_plan_on_the_first_driven_replan() -> None:
    cfg, plan = CFG.decoder_gate, arc_plan(5.0)
    calls: list[bool] = []

    def run(refined: bool) -> str:
        """Notes the decoder of a forward."""
        calls.append(refined)
        return "refined" if refined else "nominal"

    def preview(kind: str | None):
        """A preview whose guard made the given edit of the refined plan."""
        guard = GuardResult(plan, None if kind is None else 0.9, kind)
        return lambda output: decoder_gate.Preview(plan, plan, guard, False, maps(), OFFSETS_US)

    cases = ((None, ("refined", True)), ("straighten", ("nominal", False)), ("rotate", ("refined", True)))
    for kind, expected in cases:
        state = decoder_gate.DecoderGateState()
        decoder_gate.plan_with_gate(state, 0, 5.0, False, run, preview(None), cfg)
        decoder_gate.observe_plan(state, 0, plan, plan, OFFSETS_US, maps(), False, cfg)
        assert decoder_gate.plan_with_gate(state, 500_000, 5.0, False, run, preview(kind), cfg) == expected
        assert (state.straighten_latch_us is not None) == (kind == "straighten")
    assert calls == [False, True, False, True, False, False, True]


def test_stops_behind_a_closing_lead_and_ahead_of_a_road_user() -> None:
    cfg, plan = CFG.moving_safety.lead_stop, arc_plan(6.0)
    state = moving_safety.LeadStopState(first_planned_us=0)
    args = (4.0, bev.footprint(cfg.crossing_pad_m), cfg)
    assert moving_safety.apply_stops(state, plan, OFFSETS_US, maps(), 18.0, 1_500_000, 6.0, True, *args).poses is plan
    stopped = moving_safety.apply_stops(state, plan, OFFSETS_US, maps(), 14.0, 2_000_000, 6.0, True, *args)
    assert stopped.triggered and stopped.served and math.isclose(stopped.poses[-1, 0], 14.0 - 4.0 - 3.0)
    state = moving_safety.LeadStopState(first_planned_us=0, previous_lead=(18.0, 1_500_000))
    assert not moving_safety.apply_stops(state, plan, OFFSETS_US, maps(), 14.0, 2_000_000, 6.0, False, *args).triggered
    warm = moving_safety.LeadStopState(first_planned_us=1_500_000, previous_lead=(18.0, 1_500_000))
    skipped = moving_safety.apply_stops(warm, plan, OFFSETS_US, maps(), 14.0, 2_000_000, 6.0, True, *args)
    assert skipped.triggered and not skipped.served and skipped.poses is plan
    fast, crossing = arc_plan(8.0), maps(agent=vehicle(6.0, 8.0, -3.0, 3.0, 0.8))
    state = moving_safety.LeadStopState(first_planned_us=0)
    stopped = moving_safety.apply_stops(state, fast, OFFSETS_US, crossing, None, 2_000_000, 8.0, True, *args)
    assert stopped.served and math.isclose(stopped.poses[-1, 0], 6.4, rel_tol=1e-6)


def test_braking_cap_arms_on_hard_braking_behind_a_slow_lead() -> None:
    cfg = CFG.moving_safety.braking_cap
    assert math.isclose(moving_safety.stopping_distance(5.0, 4.0, 0.5, 14.0, 12.0, 4.0, cfg), 4.0)
    assert moving_safety.stopping_distance(5.0, 4.6, 0.5, 14.0, 12.0, 4.0, cfg) is None
    assert moving_safety.stopping_distance(5.0, 4.0, 0.5, None, 12.0, 4.0, cfg) is None
    assert moving_safety.stopping_distance(5.0, 4.0, 0.5, 12.0, 13.5, 4.0, cfg) is None
    state = moving_safety.BrakingCapState()
    assert moving_safety.travel_left(state, 0, 5.0, POSE, 14.0, False, 4.0, cfg) is None
    assert moving_safety.will_arm(state, 500_000, 4.0, 12.0, 4.0, cfg)
    left = moving_safety.travel_left(state, 500_000, 4.0, (2.25, 0.0, 0.0, 0.0), 12.0, False, 4.0, cfg)
    assert math.isclose(left, 8.0) and math.isclose(state.cap_m, 10.25)
    later = moving_safety.travel_left(state, 1_000_000, 3.0, (4.0, 0.0, 0.0, 0.0), 11.0, False, 4.0, cfg)
    assert math.isclose(later, 6.25)
    capped = moving_safety.capped_plan(local_plan(4.0), 6.25, 3.0, POSE, OFFSETS_US)
    assert math.isclose(capped.positions_xy[-1, 0], 6.25) and capped.times_s is TIMES
    assert moving_safety.capped_plan(local_plan(0.5), 6.25, 0.5, POSE, OFFSETS_US) is None
    made = moving_safety.capped_plan(None, 2.0, 1.0, POSE, OFFSETS_US)
    assert math.isclose(made.positions_xy[-1, 0], 2.0) and math.isclose(made.positions_xy[10, 0], 1.0)


def test_pace_gain_only_on_a_free_straight_road() -> None:
    cfg = CFG.moving_safety.pace_gain
    facts = PlanFacts(has_maps=True, readings_ok=True, guard=GuardResult(arc_plan(4.0)), shape=(2.0, 0.3))
    assert moving_safety.gain_applies(facts, 4.0, cfg)
    assert not moving_safety.gain_applies(facts, 6.0, cfg) and not moving_safety.gain_applies(facts, 0.4, cfg)
    assert not moving_safety.gain_applies(None, 4.0, cfg) and not moving_safety.gain_applies(PlanFacts(), 4.0, cfg)
    changes = ({"lead_m": 20.0}, {"beside": (2.0, 2.5, 0.8)}, {"shape": (12.0, 0.3)}, {"stop_served": True})
    changes += ({"capped": True}, {"shifted": True}, {"guard_changed": True})
    for change in changes:
        assert not moving_safety.gain_applies(PlanFacts(**{**vars(facts), **change}), 4.0, cfg), change
    assert np.allclose(moving_safety.faster_times(TIMES, cfg.gain)[-1], 6.4 / 1.03)


def test_standing_car_is_held_and_released_behind_a_departing_lead() -> None:
    state = held_start(8.25)
    assert state.holding and state.handover_lead_m == 8.25
    assert standstill.owns_replan(state, 600_000, 0.0, POSE, CFG.standstill)
    go = local_plan(0.0, 1.0)
    assert standstill.hold_step(state, 1_000_000, 0.0, 0.0, POSE, go, StripReading(8.25), CFG.standstill)
    assert standstill.hold_step(state, 1_500_000, 0.0, 0.0, POSE, local_plan(0.0), StripReading(9.25), CFG.standstill)
    assert not standstill.hold_step(state, 2_000_000, 0.0, 0.0, POSE, go, StripReading(9.75), CFG.standstill)
    assert state.release == "lead" and state.released_us == 2_000_000 and not state.holding
    far = held_start(15.25)
    assert standstill.hold_step(far, 1_000_000, 0.0, 0.0, POSE, go, StripReading(15.75), CFG.standstill)
    assert not standstill.hold_step(far, 1_500_000, 0.0, 0.0, POSE, go, StripReading(16.25), CFG.standstill)


def test_accelerating_or_moving_car_is_not_held() -> None:
    accelerating = StandstillState(first_replan_us=0)
    assert not standstill.hold_step(accelerating, 500_000, 0.1, 0.5, POSE, local_plan(0.1), None, CFG.standstill)
    assert accelerating.release == "acceleration" and accelerating.handover_acceleration_mps2 == 0.5
    assert standstill.owns_replan(accelerating, 1_000_000, 0.5, POSE, CFG.standstill)
    assert not standstill.owns_replan(accelerating, 6_000_000, 3.0, (5.0, 0.0, 0.0, 0.0), CFG.standstill)
    moving = StandstillState(first_replan_us=0)
    assert not standstill.hold_step(moving, 500_000, 4.0, 0.0, POSE, local_plan(4.0), None, CFG.standstill)
    assert moving.decided and moving.release is None
    assert standstill.leaves_replan(moving, 1_000_000, 4.0, POSE, CFG.standstill)


def test_free_space_creep_gate_and_target() -> None:
    free, far, near = StripReading(None), StripReading(14.25), StripReading(9.25)
    assert standstill.creep_gate_open(free, free, 12.5) and standstill.creep_gate_open(far, far, 12.5)
    assert standstill.creep_gate_open(far, free, 12.5)
    assert not standstill.creep_gate_open(free, far, 12.5) and not standstill.creep_gate_open(near, free, 12.5)
    assert not standstill.creep_gate_open(None, free, 12.5) and not standstill.creep_gate_open(free, None, 12.5)
    state = held_start(None)
    assert standstill.creep_target(state, False, 0.4, CFG.standstill) == (1.0, 0.5)
    assert standstill.creep_target(state, True, 0.4, CFG.standstill) == (3.5, 1.0)
    assert standstill.creep_target(state, False, 2.2, CFG.standstill) == (2.2, 0.5)


def test_release_floor_and_follow_launch() -> None:
    state = held_start(8.25)
    state.holding, state.released_us, state.release = False, 2_000_000, "lead"
    assert not standstill.floor_serves(state, 3_000_000, POSE, CFG.standstill)
    assert standstill.floor_serves(state, 4_000_000, POSE, CFG.standstill)
    assert not standstill.floor_serves(state, 4_500_000, (1.2, 0.0, 0.0, 0.0), CFG.standstill) and state.floor_cleared
    slow = local_plan(1.0)
    followed = standstill.follow_launch(state, 2_500_000, 1.0, POSE, slow, StripReading(10.25), False, CFG.standstill)
    assert followed is not None and math.isclose(followed[0][10, 0], 1.75)
    assert standstill.follow_launch(state, 3_000_000, 1.0, POSE, slow, StripReading(9.5), False, CFG.standstill) is None
    lost, back = StripReading(None), StripReading(12.25)
    assert standstill.follow_launch(state, 3_500_000, 1.0, POSE, slow, lost, False, CFG.standstill) is None
    assert standstill.follow_launch(state, 4_000_000, 1.0, POSE, slow, back, False, CFG.standstill) is None
