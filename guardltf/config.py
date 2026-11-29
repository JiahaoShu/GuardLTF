# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The parameters of GuardLTF; the defaults are the values of the submitted system (configs/guardltf.yaml)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, TypeVar

ConfigT = TypeVar("ConfigT")


@dataclasses.dataclass(frozen=True)
class PlannerConfig:
    """The frozen LTF planner and which of its outputs is driven."""

    rollout_below_mps: float = 8.0  # m/s; below it the action head's rollout is driven, else the waypoints on the path


@dataclasses.dataclass(frozen=True)
class StripConfig:
    """The strip: the part of the BEV map ahead of the car in which a predicted vehicle is a lead vehicle."""

    start_m: float = 4.0  # m ahead of the rear axle; the strip starts at the front bumper
    end_m: float = 30.0  # m ahead of the rear axle; the far end for the decisions of a moving car
    standstill_end_m: float = 24.0  # m ahead of the rear axle; the far end for the standstill decisions
    half_width_m: float = 1.2  # m to either side of the car's centre line
    probability: float = 0.5  # vehicle probability from which a cell counts as occupied


@dataclasses.dataclass(frozen=True)
class DecoderGateConfig:
    """The decoder gate: when the refined plan of the road-boundary-aware decoder replaces the nominal plan."""

    weights: str = "checkpoints/road_boundary_decoder.pth"  # the final decoder (checkpoint or planner snapshot)
    on_speed_mps: float = 0.5  # m/s; the refined plan is selected from this speed
    off_speed_mps: float = 0.3  # m/s; and deselected below this speed
    speed_gate_mps: float = 10.0  # m/s; the nominal plan at this speed and above (speed gate)
    corridor_start_m: float = -2.0  # m along the planned path; where the proximity gate's corridor starts
    corridor_end_m: float = 25.0  # m along the planned path; where it ends
    corridor_half_width_m: float = 2.0  # m; a vehicle this close to the planned path closes the proximity gate
    corridor_probability: float = 0.5  # vehicle probability from which a cell of the corridor counts as occupied
    proximity_hold_s: float = 2.0  # s; the proximity gate stays closed this long after a vehicle was seen
    follow_reach_m: float = 9.0  # m; turn-follow exemption: least distance of the vehicle from the rear axle
    follow_lateral_m: float = 2.0  # m; turn-follow exemption: the vehicle lies more than this to the side
    follow_yaw_deg: float = 40.0  # deg; turn-follow exemption: least left heading of the plan at 3 s
    follow_yaw_continue_deg: float = 15.0  # deg; the same threshold once the exemption has opened in a scene
    follow_max_speed_mps: float = 5.0  # m/s; turn-follow exemption: highest ego speed


@dataclasses.dataclass(frozen=True)
class SafeguardsConfig:
    """The guard on the predicted road and its two refinements."""

    risk_threshold: float = 0.5  # off-road probability under the footprint from which a plan leaves the road
    horizon_s: float = 3.0  # s of the plan that must stay on the road
    near_horizon_s: float = 1.5  # s; the shorter horizon tried when no candidate clears the full one
    min_rotation_deg: float = 8.0  # deg; the largest rotation tried at any speed
    max_rotation_deg: float = 15.0  # deg; the largest rotation tried at low speed
    lateral_per_second_m: float = 1.0  # m; a rotation may move the car sideways by this much within 1 s
    max_shift_m: float = 1.0  # m; the largest lateral ramp tried, in steps of 0.25 m
    handover_rotation_cap_deg: float = 5.0  # deg; an implausible rotation right after the hand-over is cut to this
    handover_rotation_low_deg: float = 7.0  # deg; on the 0.5 s replan a rotation of this size is cut as well


@dataclasses.dataclass(frozen=True)
class LeadStopConfig:
    """Stop behind a lead vehicle and ahead of a road user inside the planned footprint."""

    ttc_s: float = 1.5  # s; a lead approached with a smaller time to collision shortens the plan
    margin_m: float = 3.0  # m; the shortened plan ends this far behind the lead
    min_closing_mps: float = 0.5  # m/s; least closing speed of a trigger
    min_speed_mps: float = 1.0  # m/s; least ego speed of a trigger
    closing_slack_mps: float = 2.0  # m/s; a lead closing faster than ego speed plus this is not a lead
    slow_ttc_s: float = 2.5  # s; the threshold at low speed close behind the lead
    slow_speed_mps: float = 3.0  # m/s; "low speed" of that tier
    slow_gap_m: float = 3.0  # m; "close behind" of that tier (bumper gap)
    slow_hold_s: float = 2.0  # s; a stop of that tier is kept this long while the lead stays close
    crossing_horizon_s: float = 0.5  # s of the plan checked for a road user inside the footprint
    crossing_probability: float = 0.6  # road-user probability from which the footprint counts as occupied
    crossing_margin_m: float = 2.0  # m; the plan ends this far ahead of the occupied footprint
    crossing_pad_m: float = 0.3  # m; padding of the footprint for this check
    crossing_min_speed_mps: float = 1.0  # m/s; least ego speed of the check
    warmup_s: float = 1.0  # s after the first planned replan in which no stop is served
    max_deceleration_mps2: float = 5.0  # m/s^2; no plan is cut shorter than a stop at this deceleration
    min_cut_m: float = 2.0  # m; a cut that shortens the plan by less is not served


@dataclasses.dataclass(frozen=True)
class BrakingCapConfig:
    """Braking cap: the travel limit of a scene whose hand-over shows hard braking behind a slow lead."""

    deceleration_mps2: float = 1.5  # m/s^2; least deceleration over the hand-over
    min_speed_mps: float = 0.5  # m/s; least speed at the end of the hand-over
    max_stop_distance_m: float = 8.0  # m; largest stopping distance at that deceleration
    max_lead_speed_mps: float = 3.0  # m/s; "slow lead"
    margin_m: float = 4.0  # m added to the stopping distance


@dataclasses.dataclass(frozen=True)
class PaceGainConfig:
    """Pace gain: plans are re-timed on a free, straight road."""

    gain: float = 1.03  # factor by which the plan is driven faster
    min_speed_mps: float = 0.5  # m/s; least ego speed
    max_speed_mps: float = 6.0  # m/s; the gain applies below this speed
    max_turn_deg: float = 10.0  # deg; largest heading change of the plan within 3 s
    max_lateral_m: float = 1.0  # m; largest lateral offset of the plan within 3 s
    side_start_m: float = -5.0  # m ahead of the rear axle; where the box beside the car starts
    side_end_m: float = 20.0  # m ahead of the rear axle; where it ends
    side_half_width_m: float = 3.5  # m; its half width


@dataclasses.dataclass(frozen=True)
class RollingLaunchConfig:
    """Launch for rolling starts; the launch profile itself is the one of `LaunchConfig`."""

    max_speed_mps: float = 3.0  # m/s; the car rolls slower than this at the end of the hand-over
    min_acceleration_mps2: float = 0.5  # m/s^2; and accelerates at least this much
    lead_clear_m: float = 15.0  # m from the rear axle; no vehicle in the strip nearer than this
    road_horizon_s: float = 2.0  # s of the launch plan that must stay on the predicted road


@dataclasses.dataclass(frozen=True)
class CloseUpConfig:
    """Close-up: a car resting far behind a standing lead moves up to it."""

    gap_m: float = 3.0  # m; the bumper gap the close-up ends at
    max_speed_mps: float = 1.0  # m/s; its speed
    min_rest_gap_m: float = 3.5  # m; it starts only when the plan rests at least this far behind the lead
    max_lead_gap_m: float = 7.0  # m; and the lead is at most this far ahead of the bumper


@dataclasses.dataclass(frozen=True)
class DriftCorrectionConfig:
    """Drift correction: a plan drifting right beside a vehicle is moved left along a ramp."""

    offset_m: float = 0.30  # m; the full lateral offset
    ramp_m: float = 10.0  # m of travel over which it builds up
    drift_m: float = 0.7  # m; the plan lies at least this far to the right at 3 s
    max_yaw_deg: float = 8.0  # deg; and is nearly straight
    min_speed_mps: float = 3.0  # m/s; speed range of the rule
    max_speed_mps: float = 6.0  # m/s
    latest_s: float = 3.0  # s after the first planned replan up to which the rule may arm
    max_vehicle_lateral_m: float = 2.5  # m; lateral position of the vehicle that closed the proximity gate


@dataclasses.dataclass(frozen=True)
class MovingSafetyConfig:
    """The moving-safety module."""

    lead_stop: LeadStopConfig = LeadStopConfig()
    braking_cap: BrakingCapConfig = BrakingCapConfig()
    pace_gain: PaceGainConfig = PaceGainConfig()
    rolling_launch: RollingLaunchConfig = RollingLaunchConfig()
    close_up: CloseUpConfig = CloseUpConfig()
    drift_correction: DriftCorrectionConfig = DriftCorrectionConfig()


@dataclasses.dataclass(frozen=True)
class LaunchConfig:
    """The launch profile of a car that accelerated at the hand-over (standing or rolling)."""

    window_s: float = 5.0  # s after the hand-over in which the launch may act
    min_acceleration_mps2: float = 0.8  # m/s^2; the hand-over acceleration is clipped to this range
    max_acceleration_mps2: float = 1.5  # m/s^2
    max_speed_mps: float = 4.0  # m/s; the profile's top speed
    clear_m: float = 6.0  # m ahead of the bumper that the strip must be free of vehicles
    overrun_m: float = 2.0  # m; the launch may pass the end of the planner's path by this much


@dataclasses.dataclass(frozen=True)
class StandstillConfig:
    """The standstill module: hold, release and launch, free-space creep."""

    standstill_speed_mps: float = 0.3  # m/s; a car slower than this at the end of the hand-over stands
    handover_s: float = 0.5  # s after the first replan at which the hand-over is judged
    release_acceleration_mps2: float = 0.2  # m/s^2; a plan (or the hand-over) accelerating more than this departs
    acceleration_window_s: float = 2.0  # s of the plan over which its acceleration is measured
    creep_m: float = 1.0  # m; the creep that every held car is allowed
    creep_speed_mps: float = 0.5  # m/s; its speed
    near_lead_m: float = 10.0  # m from the rear axle; a lead within this distance is a near lead
    near_recede_m: float = 0.5  # m; a near lead releases the car once it has receded by this much
    near_recede_rate_mps: float = 0.5  # m/s; and recedes at least this fast
    far_recede_m: float = 1.0  # m; the same for a lead farther ahead
    far_recede_rate_mps: float = 1.0  # m/s
    floor_m: float = 1.0  # m; a released car that has not moved this far
    floor_s: float = 2.0  # s after its release is served the creep
    follow_headway_s: float = 1.0  # s; time headway kept to a near lead after the release
    follow_margin_m: float = 0.5  # m added to the headway
    follow_acceleration_mps2: float = 1.5  # m/s^2; acceleration of the follow launch
    follow_max_speed_mps: float = 5.0  # m/s; its top speed
    follow_latest_release_s: float = 3.5  # s; only a release up to this time after the first replan is followed
    free_creep_m: float = 3.5  # m; free-space creep distance L_c from the first pose
    free_creep_speed_mps: float = 1.0  # m/s; its speed
    far_lead_m: float = 12.5  # m from the rear axle; a lead at least this far away does not block the creep
    launch: LaunchConfig = LaunchConfig()


@dataclasses.dataclass(frozen=True)
class DetectorConfig:
    """The near-field detector of the free-space creep."""

    model: str = "checkpoints/near_field_detector.ts"  # the TorchScript module
    meta: str = "checkpoints/near_field_detector.meta.json"  # its description (heads, camera, crop, input size)
    free_distance_m: float = 8.0  # m; d_f, the head "gap of at least 8 m" decides
    logit_threshold: float = 3.5  # the road counts as free when that head's logit exceeds this
    max_frame_age_s: float = 0.75  # s; an older camera frame gives no verdict


@dataclasses.dataclass(frozen=True)
class GuardLTFConfig:
    """Every parameter of the decision layer and of the two added networks."""

    planner: PlannerConfig = PlannerConfig()
    strip: StripConfig = StripConfig()
    decoder_gate: DecoderGateConfig = DecoderGateConfig()
    safeguards: SafeguardsConfig = SafeguardsConfig()
    moving_safety: MovingSafetyConfig = MovingSafetyConfig()
    standstill: StandstillConfig = StandstillConfig()
    detector: DetectorConfig = DetectorConfig()


def config_from_dict(values: dict[str, Any], cls: type[ConfigT] = GuardLTFConfig) -> ConfigT:
    """
    Builds a config from nested mappings; a key that is left out keeps its default.

    Args:
        values: the values by field name, one nested mapping per group.
        cls: the config class to build.

    Returns:
        the config.

    Raises:
        ValueError: if a key names no field of the config.
    """
    fields = {field.name: field for field in dataclasses.fields(cls)}  # pyright: ignore[reportArgumentType]
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise ValueError(f"{cls.__name__} has no field {unknown}")
    kwargs: dict[str, Any] = {}
    for name, value in values.items():
        default = fields[name].default
        if dataclasses.is_dataclass(default):
            kwargs[name] = config_from_dict(value or {}, type(default))
        else:
            kwargs[name] = type(default)(value)
    return cls(**kwargs)


def load_config(path: str | Path) -> GuardLTFConfig:
    """
    Reads a config from a YAML file such as configs/guardltf.yaml.

    Args:
        path: the YAML file.

    Returns:
        the config.
    """
    import yaml

    with open(path, encoding="utf-8") as handle:
        return config_from_dict(yaml.safe_load(handle) or {})
