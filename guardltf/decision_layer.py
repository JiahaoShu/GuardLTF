# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The risk-aware decision layer: the state it keeps for each scene and the sequence of one replan that turns the
planner's output into the served plan."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import math
import threading
import types
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from guardltf import bev, decoder_gate, moving_safety, planner, plans, road_guard, standstill, targeted_checks
from guardltf.config import GuardLTFConfig
from guardltf.decoder_gate import DecoderGateState
from guardltf.detector import NearFieldDetector, decode_image
from guardltf.moving_safety import BrakingCapState, LeadStopState
from guardltf.planner import ForwardHook, build_refined_decoder
from guardltf.plans import LocalPlan
from guardltf.replan import PlanFacts, Replan, StripReading, read_facts
from guardltf.road_guard import DeadEndState
from guardltf.standstill import StandstillState
from guardltf.targeted_checks import CloseUpState, DriftCorrectionState

LOG = logging.getLogger(__name__)


@dataclasses.dataclass
class SessionState:
    """Everything the decision layer remembers about one scene; each module owns one part."""

    uuid: str
    standstill: StandstillState
    gate: DecoderGateState = dataclasses.field(default_factory=DecoderGateState)
    stops: LeadStopState = dataclasses.field(default_factory=LeadStopState)
    drift: DriftCorrectionState = dataclasses.field(default_factory=DriftCorrectionState)
    dead_end: DeadEndState = dataclasses.field(default_factory=DeadEndState)
    close_up: CloseUpState = dataclasses.field(default_factory=CloseUpState)
    braking_cap: BrakingCapState = dataclasses.field(default_factory=BrakingCapState)
    # The newest reading of the standstill strip, kept across replans without a BEV map.
    latest_reading: StripReading | None = None
    # The first replan on which the road guard ran; the hand-over rotation cap counts from it.
    first_guarded_us: int | None = None
    # The replan in flight; the lock keeps the replans of one scene apart.
    replan: Replan | None = None
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)


class DecisionLayer:
    """
    Owns the per-scene state and applies the modules of the decision layer to every replan.

    A replan has two stages. The plan stage (`after_plan`) works on the planner's rig-frame poses right after the
    forward, for which the decoder gate has selected the decoder: the road guard checks the plan and the moving-safety
    module may shorten or shift it. The serve stage (`serve`) works on the plan in the local frame: the standstill
    module decides for a standing car, and the moving-safety module re-times the plan of a moving one. An internal
    error in a module leaves the plan as it was before that module.
    """

    def __init__(self, cfg: GuardLTFConfig, decode_frame: Callable[[bytes], np.ndarray] = decode_image) -> None:
        """
        Sets up the layer; the policy is attached once it has loaded.

        Args:
            cfg: the parameters.
            decode_frame: the decoder of the camera frames the near-field detector reads.
        """
        self._cfg = cfg
        self._detector = NearFieldDetector(cfg.detector, decode_frame)
        self._geometry = bev.BevGeometry()
        self._hook: ForwardHook | None = None
        self._foot = bev.footprint()
        self._crossing_foot = bev.footprint(cfg.moving_safety.lead_stop.crossing_pad_m)
        self._sessions: dict[str, SessionState] = {}
        self._lock = threading.Lock()
        self._reported: set[str] = set()

    def attach_policy(self, policy: Any) -> None:
        """
        Prepares a loaded policy: builds the refined decoder, hooks the forward and loads the detector.

        Args:
            policy: the frozen LTF planner.

        Raises:
            ValueError: if the policy lacks a head the layer reads or the decoder weights do not fit it.
        """
        planner.check_policy(policy)
        self._geometry = bev.geometry_from_policy_config(policy.policy_config)
        self._hook = ForwardHook(policy, build_refined_decoder(policy, self._cfg.decoder_gate.weights))
        first_parameter = next(iter(policy.parameters()), None)
        self._detector.load(getattr(first_parameter, "device", "cpu"))

    def keep_frame(self, session_uuid: str, logical_id: Any, frame_end_us: int, image_bytes: bytes) -> None:
        """Hands a camera frame to the near-field detector, which keeps the newest of its camera."""
        with self._fail_safe("near-field detector", "the frame is not kept"):
            self._detector.keep_frame(str(session_uuid), logical_id, frame_end_us, image_bytes)

    def close_session(self, session_uuid: str) -> None:
        """Drops the state of a closed scene."""
        with self._lock:
            self._sessions.pop(session_uuid, None)
        self._detector.forget(str(session_uuid))

    @contextlib.contextmanager
    def _fail_safe(self, module: str, consequence: str) -> Iterator[None]:
        """Contains an internal error of one module; each module is reported once."""
        try:
            yield
        except Exception as error:
            if module not in self._reported:
                self._reported.add(module)
                LOG.warning(f"{module} failed, {consequence}: {type(error).__name__}: {error}")

    @contextlib.contextmanager
    def replanning(
        self,
        session_uuid: str,
        time_us: int,
        speed_mps: float,
        acceleration_mps2: float,
        pose: Sequence[float] | None,
    ) -> Iterator[SessionState]:
        """
        Opens one replan of a scene and judges, before the planner runs, which modules may act on it.

        Args:
            session_uuid: the scene's id.
            time_us: the time of the replan.
            speed_mps: the ego speed.
            acceleration_mps2: the ego acceleration.
            pose: the ego pose (x, y, z, yaw) in the local frame, if known.

        Yields:
            the scene's state with the replan in flight.
        """
        with self._lock:
            state = self._sessions.get(session_uuid)
            if state is None:
                state = SessionState(str(session_uuid), StandstillState(first_replan_us=int(time_us)))
                self._sessions[session_uuid] = state
        with state.lock:
            judged = (state.standstill, int(time_us), speed_mps, pose, self._cfg.standstill)
            owned, moving = standstill.owns_replan(*judged), standstill.leaves_replan(*judged)
            state.replan = Replan(int(time_us), float(speed_mps), float(acceleration_mps2), pose, owned, moving)
            try:
                yield state
            finally:
                state.replan = None

    def planning_session(self, session_uuid: str) -> SessionState | None:
        """The state of a scene whose replan is in flight, else None."""
        with self._lock:
            state = self._sessions.get(session_uuid)
        return state if state is not None and state.replan is not None else None

    # ------------------------------------------------------------------------------------------------ plan stage

    @contextlib.contextmanager
    def forwards(self, state: SessionState, offsets_us: Sequence[int]) -> Iterator[Any]:
        """
        Lets the decoder gate run the policy's forwards during the upstream _plan call of this thread.

        Yields:
            an object whose `predictions` hold the forward's output after the call (None without a hooked policy).
        """
        replan = state.replan

        def select(run_forward: Callable[[bool], Any]) -> Any:
            """Runs the forwards of this replan and notes which decoder planned."""
            predictions, replan.refined = decoder_gate.plan_with_gate(
                state.gate, replan.time_us, replan.speed_mps, replan.owned_by_standstill, run_forward,
                lambda output: self._preview(state, output, offsets_us), self._cfg.decoder_gate,
            )  # fmt: skip
            return predictions

        if self._hook is None:
            yield types.SimpleNamespace(predictions=None)
            return
        with self._hook.planning(select) as slot:
            yield slot

    def _representation(self, driven: np.ndarray, predictions: Any, speed_mps: float) -> np.ndarray:
        """The plan representation driven at this speed; the upstream driver's poses after an internal error."""
        with self._fail_safe("plan representation", "the planner's driven poses are served"):
            return planner.select_representation(driven, predictions, speed_mps, self._cfg.planner)
        return driven

    def _safeguard(
        self,
        state: SessionState,
        poses: np.ndarray,
        offsets_us: Sequence[int],
        maps: bev.BevMaps,
    ) -> road_guard.Safeguarded:
        """Road guard and hand-over rotation cap on one plan of the replan in flight; changes no state."""
        replan = state.replan
        age_us = 0 if state.first_guarded_us is None else replan.time_us - state.first_guarded_us
        return road_guard.safeguard(poses, offsets_us, maps, replan.speed_mps, age_us, self._foot, self._cfg.safeguards)

    def _preview(self, state: SessionState, predictions: Any, offsets_us: Sequence[int]) -> decoder_gate.Preview | None:
        """What the safeguards would make of a forward's plan; None without a BEV map."""
        logits = planner.bev_logits(predictions)
        maps = None if logits is None else bev.class_maps(logits[0], self._geometry)
        if maps is None:
            return None
        pre_guard = self._representation(planner.driven_poses(predictions), predictions, state.replan.speed_mps)
        guard, guarded, capped = self._safeguard(state, pre_guard, offsets_us, maps)
        return decoder_gate.Preview(pre_guard, guarded, guard, capped, maps, offsets_us)

    def after_plan(
        self,
        state: SessionState,
        driven: np.ndarray,
        predictions: Any,
        offsets_us: Sequence[int],
    ) -> np.ndarray:
        """
        The plan stage: turns the planner's output of one replan into the rig-frame plan to drive.

        Args:
            state: the scene's state with the replan in flight.
            driven: the poses the upstream driver would drive.
            predictions: the output of the forward they come from, or None when it was not captured.
            offsets_us: the planner's trajectory offsets.

        Returns:
            the (x, y, yaw) poses to drive.
        """
        replan, cfg, gate = state.replan, self._cfg, state.gate
        pre_guard = poses = self._representation(driven, predictions, replan.speed_mps)
        maps = guard = None
        with self._fail_safe("road guard", "plan unchanged"):
            logits = planner.bev_logits(predictions)
            read = None if logits is None else bev.class_maps(logits[0], self._geometry)
            if read is not None:
                strip_m = cfg.strip.standstill_end_m - cfg.strip.start_m
                lead_m = bev.strip_lead(read.agent, read.geometry, cfg.strip, strip_m)
                state.latest_reading = replan.standstill_reading = StripReading(lead_m)
                guard, poses, capped = self._safeguard(state, pre_guard, offsets_us, read)
                state.first_guarded_us = replan.time_us if state.first_guarded_us is None else state.first_guarded_us
                if capped and gate.cap_latch_us is None:
                    gate.cap_latch_us = replan.time_us
                maps = read
        changed = poses is not pre_guard
        straightened = replan.refined and guard is not None and guard.edit in ("straighten", "shift")
        scanned = (replan.time_us, poses, pre_guard, offsets_us, maps)
        decoder_gate.observe_plan(gate, *scanned, straightened, cfg.decoder_gate)
        with self._fail_safe("dead-end hold", "plan unchanged"):
            replan.dead_end = road_guard.observe_dead_end(state.dead_end, guard, poses, offsets_us, replan.speed_mps)
        served, blocked = self._stops(state, poses, offsets_us, maps, guard, changed)
        shifted = served
        with self._fail_safe("drift correction", "plan unshifted"):
            shifted = targeted_checks.correct_drift(
                state.drift, served, pre_guard, offsets_us, maps, guard, changed, blocked, gate.vehicle_closure,
                replan.time_us, replan.speed_mps, replan.stops_allowed, self._foot,
                cfg.moving_safety.drift_correction, cfg.safeguards,
            )  # fmt: skip
        replan.facts.shifted = shifted is not served
        if changed or shifted is not poses:
            LOG.debug(f"session {state.uuid} t={replan.time_us / 1e6:.1f}s: plan changed by guard, stop or shift")
        return shifted

    def _stops(
        self,
        state: SessionState,
        poses: np.ndarray,
        offsets_us: Sequence[int],
        maps: bev.BevMaps | None,
        guard: road_guard.GuardResult | None,
        guard_changed: bool,
    ) -> tuple[np.ndarray, bool]:
        """Takes this replan's readings and applies the stops: the plan and whether a stop shortened it or failed."""
        replan, cfg = state.replan, self._cfg
        replan.facts = PlanFacts(has_maps=maps is not None)
        if state.stops.first_planned_us is None:
            state.stops.first_planned_us = replan.time_us
        if maps is None:
            return poses, False
        with self._fail_safe("moving-safety stops", "plan unchanged"):
            facts = read_facts(poses, offsets_us, maps, guard, guard_changed, cfg)
            stop = moving_safety.apply_stops(
                state.stops, poses, offsets_us, maps, facts.lead_m, replan.time_us, replan.speed_mps,
                replan.stops_allowed, cfg.strip.start_m, self._crossing_foot, cfg.moving_safety.lead_stop,
            )  # fmt: skip
            facts.stop_triggered, facts.stop_served = stop.triggered, stop.served
            replan.facts = facts
            return stop.poses, stop.served
        return poses, True

    # ----------------------------------------------------------------------------------------------- serve stage

    def serve(
        self,
        state: SessionState,
        plan: LocalPlan | None,
        offsets_us: Sequence[int],
        inference_lock: Any,
    ) -> LocalPlan | None:
        """
        The serve stage: decides the plan that is handed to the controller on this replan.

        Args:
            state: the scene's state with the replan in flight.
            plan: the planner's plan in the local frame, or None when the driver did not plan.
            offsets_us: the planner's trajectory offsets, for a plan made here.
            inference_lock: the lock that serialises the forwards on the policy's device.

        Returns:
            the plan to serve; `plan` itself when no module changed it, None to keep serving the previous plan.
        """
        replan, cfg, hold = state.replan, self._cfg, state.standstill
        facts = replan.facts if replan.facts is not None else PlanFacts()
        served, planner_serves = self._standstill(state, plan, offsets_us, inference_lock)
        untouched = planner_serves
        if served is not None:
            window_s = cfg.standstill.launch.window_s
            in_window = hold.release == "acceleration" and (replan.time_us - hold.handover_us) / 1e6 < window_s
            with self._fail_safe("close-up", "plan unchanged"):
                moved = targeted_checks.close_up(
                    state.close_up, served, replan.time_us, replan.speed_mps, replan.pose, facts,
                    planner_serves and not in_window, cfg.moving_safety.close_up, cfg.strip,
                    cfg.safeguards.risk_threshold,
                )  # fmt: skip
                if moved is not None:
                    served, untouched = LocalPlan(served.times_s, *moved), False
            if planner_serves and replan.dead_end is not None:
                with self._fail_safe("dead-end hold", "plan unchanged"):
                    holds = road_guard.dead_end_holds(state.dead_end, replan.dead_end)
                    if holds:
                        served = LocalPlan(served.times_s, *plans.stationary(served.times_s, replan.pose))
                        planner_serves = False
                    if holds is not None:
                        state.dead_end.holding = holds
        with self._fail_safe("braking cap", "plan served without the cap"):
            left_m = moving_safety.travel_left(
                state.braking_cap, replan.time_us, replan.speed_mps, replan.pose, facts.lead_m,
                hold.was_held or hold.released_us is not None, cfg.strip.start_m, cfg.moving_safety.braking_cap,
            )  # fmt: skip
            if left_m is not None:
                capped = moving_safety.capped_plan(served, left_m, replan.speed_mps, replan.pose, offsets_us)
                if capped is not None:
                    served, facts.capped = capped, True
        pace = cfg.moving_safety.pace_gain
        if served is not None and planner_serves and untouched:
            if moving_safety.gain_applies(replan.facts, replan.speed_mps, pace):
                served = served._replace(times_s=moving_safety.faster_times(served.times_s, pace.gain))
        if served is not plan:
            LOG.debug(f"session {state.uuid} t={replan.time_us / 1e6:.1f}s: the served plan is not the planner's own")
        return served

    def _standstill(
        self,
        state: SessionState,
        plan: LocalPlan | None,
        offsets_us: Sequence[int],
        inference_lock: Any,
    ) -> tuple[LocalPlan | None, bool]:
        """The standstill module and the hand-over launches: the plan so far and whether it is the planner's own."""
        replan, hold, cfg = state.replan, state.standstill, self._cfg.standstill
        reading = state.latest_reading
        with self._fail_safe("far-lead compensation", "the lead's distance is read as it is"):
            reading = standstill.compensated(hold, state.latest_reading, replan.pose, cfg)
        at_handover = not hold.decided
        holding = standstill.hold_step(
            hold, replan.time_us, replan.speed_mps, replan.acceleration_mps2, replan.pose, plan, reading, cfg,
        )  # fmt: skip
        with self._fail_safe("free-space creep", "held cars keep the basic creep"):
            standstill.record_handover(hold, replan.standstill_reading, replan.pose)
        if at_handover and hold.decided:
            with self._fail_safe("launch for rolling starts", "no launch in this scene"):
                standstill.judge_rolling_start(
                    hold, replan.time_us, replan.speed_mps, replan.acceleration_mps2, self._cfg
                )
        times_s = plan.times_s if plan is not None else plans.plan_times_s(offsets_us)
        if holding:
            creep = plans.creep(times_s, hold.origin, replan.pose, *self._creep(state, inference_lock))
            return LocalPlan(times_s, *creep), False
        with self._fail_safe("release and launch", "the planner's plan is served"):
            departure = self._departure(state, plan, times_s)
            if departure is not None:
                return LocalPlan(times_s, *departure), False
        return plan, True

    def _creep(self, state: SessionState, inference_lock: Any) -> tuple[float, float]:
        """Distance and speed of a held car's creep: the free-space creep when strip and detector grant it."""
        replan, hold, cfg = state.replan, state.standstill, self._cfg.standstill
        crept_m = plans.distance_ahead(hold.origin, replan.pose)
        free = False
        with self._fail_safe("near-field detector", "held cars keep the basic creep"):
            free = (
                standstill.creep_gate_open(hold.handover_reading, replan.standstill_reading, cfg.far_lead_m)
                and math.isfinite(replan.speed_mps)
                and self._detector.road_is_free(state.uuid, replan.time_us, inference_lock)
            )
        return standstill.creep_target(hold, free, crept_m, cfg)

    def _departure(
        self,
        state: SessionState,
        plan: LocalPlan | None,
        times_s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """After a release or a rolling start: positions and yaws of a launch or of the release floor's creep."""
        replan, hold, cfg = state.replan, state.standstill, self._cfg
        facts = replan.facts if replan.facts is not None else PlanFacts()
        rolling = hold.released_us is None and hold.rolling
        if hold.released_us is None and not rolling:
            return None
        window = None
        if plan is not None and replan.pose is not None:
            window = standstill.launch_window(hold, replan.time_us, cfg)
        if window is standstill.LaunchWindow.ROLLING and self._braking_claims(state, facts):
            return None
        if window is not None:
            outcome, launched = standstill.attempt_launch(
                hold, plan, replan.pose, replan.speed_mps, facts, self._foot, cfg
            )
            if outcome is not standstill.LaunchOutcome.PASS:
                return launched
        if rolling:
            return None
        if hold.release == "lead":
            followed = standstill.follow_launch(
                hold, replan.time_us, replan.speed_mps, replan.pose, plan, state.latest_reading, facts.stop_served,
                cfg.standstill,
            )  # fmt: skip
            if followed is not None:
                return followed
        if not standstill.floor_serves(hold, replan.time_us, replan.pose, cfg.standstill):
            return None
        floor_m, speed_mps = cfg.standstill.floor_m, cfg.standstill.creep_speed_mps
        return plans.creep(times_s, hold.origin, replan.pose, floor_m, speed_mps)

    def _braking_claims(self, state: SessionState, facts: PlanFacts) -> bool:
        """Whether a stop, the dead-end hold or the braking cap claims this replan, so that a rolling launch yields."""
        replan, cfg = state.replan, self._cfg
        dead_end = replan.dead_end is not None and (state.dead_end.holding or replan.dead_end.trigger)
        cap = (state.braking_cap, replan.time_us, replan.speed_mps, facts.lead_m, cfg.strip.start_m)
        return (
            facts.stop_triggered or facts.stop_served or dead_end
            or moving_safety.will_arm(*cap, cfg.moving_safety.braking_cap)
        )  # fmt: skip
