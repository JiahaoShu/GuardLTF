# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The GuardLTF overrides of the AlpaSim driver service, as a mixin that does not import the upstream package."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np

from guardltf.config import GuardLTFConfig
from guardltf.decision_layer import DecisionLayer
from guardltf.detector import decode_image
from guardltf.plans import LocalPlan


class GuardLTFDriverMixin:
    """
    Adds the decision layer to a driver with the interface of py123d-garage's GarageDriver.

    The base class provides _plan, _replan, submit_image_observation, close_session, _lock and _inference_lock; the
    class attribute `cached_plan_class` names the base driver's CachedPlan.
    """

    cached_plan_class: Any = None

    def __init__(
        self,
        *args: Any,
        guardltf_config: GuardLTFConfig | None = None,
        decode_frame: Callable[[bytes], np.ndarray] = decode_image,
        **kwargs: Any,
    ) -> None:
        """
        Creates the decision layer, then the base driver (which may start loading the policy at once).

        Args:
            args: the base driver's positional arguments.
            guardltf_config: the GuardLTF parameters; the submitted values when left out.
            decode_frame: the decoder of the camera frames the near-field detector reads.
            kwargs: the base driver's keyword arguments.
        """
        self._decision_layer = DecisionLayer(guardltf_config or GuardLTFConfig(), decode_frame)
        super().__init__(*args, **kwargs)

    def attach_policy(self, policy: Any) -> None:
        """
        Prepares a loaded policy for the decision layer; call it before the policy plans.

        Args:
            policy: the frozen LTF planner.
        """
        self._decision_layer.attach_policy(policy)

    def _plan(self, policy: Any, session: Any, session_uuid: str) -> np.ndarray:
        """
        Runs the policy with the decoder the decoder gate selects and applies the plan stage of the decision layer.

        Args:
            policy: the loaded policy.
            session: the rollout to plan for.
            session_uuid: the rollout's id.

        Returns:
            the (x, y, yaw) poses to drive in the rig frame of the current ego pose.
        """
        state = self._decision_layer.planning_session(session_uuid)
        if state is None:
            return super()._plan(policy, session, session_uuid)
        offsets_us = list(policy.policy_config.trajectory_offsets_us)
        with self._decision_layer.forwards(state, offsets_us) as forward:
            driven = super()._plan(policy, session, session_uuid)
        return self._decision_layer.after_plan(state, driven, forward.predictions, offsets_us)

    def _replan(
        self,
        policy: Any,
        session: Any,
        session_uuid: str,
        ego_pose_local: Any,
        time_now_us: int,
        offsets_us: list[int],
    ) -> Any:
        """
        Plans as the base driver does and applies the serve stage of the decision layer.

        Args:
            policy: the loaded policy.
            session: the rollout to plan for.
            session_uuid: the rollout's id.
            ego_pose_local: the latest (x, y, z, yaw) of the ego in the local frame.
            time_now_us: the runtime's current time.
            offsets_us: the policy's trajectory offsets.

        Returns:
            the plan to serve, or None to keep serving the previous one.
        """
        with self._lock:
            speed_mps = float(session.speed_mps)
            acceleration_mps2 = float(getattr(session, "acceleration_mps2", 0.0) or 0.0)
        layer = self._decision_layer
        with layer.replanning(session_uuid, int(time_now_us), speed_mps, acceleration_mps2, ego_pose_local) as state:
            cached = super()._replan(policy, session, session_uuid, ego_pose_local, time_now_us, offsets_us)
            plan = None
            if cached is not None:
                arrays = (cached.times_s, cached.positions_xy, cached.yaws)
                plan = LocalPlan(*(np.asarray(array, dtype=np.float64) for array in arrays))
            served = layer.serve(state, plan, offsets_us, self._inference_lock)
        if served is plan:
            return cached
        fields = {"created_time_us": int(time_now_us), **served._asdict()}
        return dataclasses.replace(cached, **fields) if cached is not None else self.cached_plan_class(**fields)

    def submit_image_observation(self, request: Any, context: Any) -> Any:
        """Keeps the frame for the near-field detector, then appends it to the rollout's scene."""
        image = request.camera_image
        self._decision_layer.keep_frame(request.session_uuid, image.logical_id, image.frame_end_us, image.image_bytes)
        return super().submit_image_observation(request, context)

    def close_session(self, request: Any, context: Any) -> Any:
        """Closes a rollout and drops its decision-layer state."""
        self._decision_layer.close_session(request.session_uuid)
        return super().close_session(request, context)
