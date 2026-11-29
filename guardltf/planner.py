# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The frozen LTF planner: reading its output, the road-boundary-aware decoder (a copy of its trajectory decoder with
fine-tuned weights) and the hook on its forward that runs the decoder the decoder gate selects."""

from __future__ import annotations

import contextlib
import copy
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np

from guardltf import plans
from guardltf.config import PlannerConfig


# ------------------------------------------------------------------------------------------------ planner output


def check_policy(policy: Any) -> None:
    """
    Checks that the policy has the heads the decision layer reads.

    Args:
        policy: the loaded policy.

    Raises:
        ValueError: if the policy does not drive its waypoints or lacks the action or the path head.
    """
    planning = getattr(getattr(policy, "policy_config", None), "planning_config", None)
    driven = getattr(getattr(planning, "flow_config", None), "driven_output", None)
    if driven != "waypoints":
        raise ValueError(f"the planner must drive its waypoints, got driven_output={driven!r}")
    if getattr(planning, "unicycle_action_config", None) is None:
        raise ValueError("the planner has no action head (planning_config.unicycle_action_config)")
    if getattr(planning, "path_config", None) is None:
        raise ValueError("the planner has no path head (planning_config.path_config)")


def _first_sample(column: Any) -> np.ndarray | None:
    """The first sample of a prediction column as float64, or None for a column the planner did not output."""
    if column is None:
        return None
    if hasattr(column, "detach"):
        return column.detach()[0].float().cpu().numpy().astype(np.float64)
    return np.asarray(column, dtype=np.float64)[0]


def driven_poses(predictions: Any) -> np.ndarray:
    """
    Reads the poses the planner drives, as the upstream driver converts them.

    Args:
        predictions: the output of one forward of the policy.

    Returns:
        the (x, y, yaw) poses (num_poses, 3) in the rig frame.
    """
    trajectory = getattr(predictions, "ego_trajectory_se2", None)
    if trajectory is None:
        trajectory = predictions.trajectory
    if hasattr(trajectory, "detach"):
        return trajectory[0].float().cpu().numpy().astype(np.float64)
    return np.asarray(trajectory, dtype=np.float32)[0].astype(np.float64)


def select_representation(driven: np.ndarray, predictions: Any, speed_mps: float, cfg: PlannerConfig) -> np.ndarray:
    """
    Selects the plan representation that is driven at this speed.

    Args:
        driven: the poses the upstream driver would drive (the waypoints).
        predictions: the output of the forward they come from.
        speed_mps: the ego speed.
        cfg: the planner parameters.

    Returns:
        the rollout of the action head below rollout_below_mps, else the waypoints placed on the predicted path;
        the driven poses themselves when the column is missing.
    """
    if float(speed_mps) < cfg.rollout_below_mps:
        rollout = _first_sample(getattr(predictions, "rollout", None))
        return driven if rollout is None or np.shape(rollout) != np.shape(driven) else rollout
    if not float(speed_mps) >= 0.0:
        return driven
    path = _first_sample(getattr(predictions, "path", None))
    return driven if path is None or len(path) < 1 else plans.place_on_path(driven, path)


def bev_logits(predictions: Any) -> Any:
    """
    Reads the BEV semantic logits of a forward.

    Args:
        predictions: the output of one forward of the policy, or None.

    Returns:
        the logits (batch, classes, height, width), or None when the forward has none.
    """
    if predictions is None:
        return None
    logits = getattr(predictions, "bev_semantic", None)
    if logits is None and getattr(predictions, "first_member", None) is not None:
        logits = getattr(predictions.first_member, "bev_semantic", None)
    return logits


# ----------------------------------------------------------------------------------- road-boundary-aware decoder


PLANNER_PREFIX = "planning_decoder."
# Constants in a checkpoint that the planner's context encoder drops before loading.
_DROPPED_CONSTANTS = (
    "ego_history_normalization_constants",
    "velocity_normalization_constants",
    "acceleration_normalization_constants",
    "target_points_normalization_constants",
)


def _is_dropped(key: str) -> bool:
    """Whether a checkpoint key is a constant that the planner drops before loading."""
    head, _, name = str(key).rpartition(".")
    return name in _DROPPED_CONSTANTS and ("." + head).endswith(".planning_context_encoder")


def _is_decoder_tensor(key: str) -> bool:
    """Whether a key of the policy's state dict is a tensor of the trajectory decoder."""
    return key.startswith(PLANNER_PREFIX) and not _is_dropped(key)


def policy_state_dict(checkpoint: Any) -> dict[str, Any]:
    """
    Reads the policy's state dict from a loaded weights file.

    Args:
        checkpoint: a Lightning checkpoint (its "state_dict" keys start with "policy.") or a plain state dict.

    Returns:
        the tensors by their name in the policy.
    """
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"expected a dict of tensors, got {type(checkpoint).__name__}")
    if "state_dict" not in checkpoint:
        return {str(key): value for key, value in checkpoint.items()}
    return {str(key).removeprefix("policy."): value for key, value in checkpoint["state_dict"].items()}


def _same(a: Any, b: Any) -> bool:
    """Whether two tensors agree in type, shape and content."""
    return a.dtype == b.dtype and a.shape == b.shape and bool((a.detach().cpu() == b.detach().cpu()).all())


def decoder_tensors(file_state: Mapping[str, Any], policy: Any) -> dict[str, Any]:
    """
    Selects the decoder's tensors from a weights file after checking the file against the frozen planner.

    Args:
        file_state: the file's tensors by their name in the policy.
        policy: the loaded policy with the public weights.

    Returns:
        the tensors to load into the copy of the decoder, by their name in the decoder.

    Raises:
        ValueError: if the file's decoder tensors are neither the decoder's state dict nor its parameters, differ in
            type or shape, change a buffer, or if the file carries other weights than the frozen planner's.
    """
    public = policy.state_dict()
    parameters = {PLANNER_PREFIX + name for name, _ in policy.planning_decoder.named_parameters()}
    decoder = {key: value for key, value in file_state.items() if _is_decoder_tensor(key)}
    public_decoder = {key for key in public if _is_decoder_tensor(key)}
    if not decoder or set(decoder) not in (public_decoder, parameters):
        raise ValueError(f"{len(decoder)} decoder tensors are neither the decoder's state dict nor its parameters")
    for key, value in decoder.items():
        if value.dtype != public[key].dtype or value.shape != public[key].shape:
            raise ValueError(f"{key}: type or shape differs from the planner's decoder")
        if key not in parameters and not _same(value, public[key]):
            raise ValueError(f"{key}: a buffer of the decoder differs from the planner's")
    others = {key: value for key, value in file_state.items() if not key.startswith(PLANNER_PREFIX)}
    if others and set(others) != {key for key in public if not key.startswith(PLANNER_PREFIX)}:
        raise ValueError("the file's weights outside the decoder are not the frozen planner's set")
    changed = sorted(key for key, value in others.items() if not _same(value, public[key]))
    if changed:
        raise ValueError(f"the file changes weights of the frozen planner: {changed[:3]}")
    return {key[len(PLANNER_PREFIX) :]: value for key, value in decoder.items()}


def build_refined_decoder(policy: Any, weights_file: str) -> Any:
    """
    Builds the road-boundary-aware decoder next to the planner's own trajectory decoder.

    Args:
        policy: the loaded policy; its planning_decoder is copied, not changed.
        weights_file: a checkpoint of the fine-tuned policy or a snapshot of the decoder's parameters.

    Returns:
        the decoder module, on the policy's device, with gradients off.
    """
    import torch

    file_state = policy_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
    tensors = decoder_tensors(file_state, policy)
    refined = copy.deepcopy(policy.planning_decoder)
    state = dict(refined.state_dict())
    state.update(tensors)
    refined.load_state_dict(state, strict=True)
    refined.requires_grad_(False)
    return refined


# -------------------------------------------------------------------------------------------------- forward hook


# Runs the forwards of one replan: it is given a function that runs one forward (with the refined decoder when its
# argument is True) and returns the predictions to plan from.
Selector = Callable[[Callable[[bool], Any]], Any]


class _Slot:
    """The request of the replan that is planning on this thread, and the predictions it got."""

    def __init__(self, selector: Selector) -> None:
        """
        Opens the slot for one call of the upstream _plan.

        Args:
            selector: runs the forwards of the replan.
        """
        self.selector = selector
        self.predictions: Any = None


class ForwardHook:
    """
    Wraps policy.forward and swaps the policy's trajectory decoder for the forwards that ask for the refined one.

    The upstream driver calls policy.forward inside its _plan and returns only the driven poses, so the gate's
    decision and the forward's predictions are carried through one thread-local slot, set around the call of _plan.
    """

    def __init__(self, policy: Any, refined_decoder: Any) -> None:
        """
        Installs the hook on a loaded policy.

        Args:
            policy: the policy; its planning_decoder is the nominal decoder.
            refined_decoder: the road-boundary-aware decoder.
        """
        self._policy = policy
        self._nominal_decoder = policy.planning_decoder
        self._refined_decoder = refined_decoder
        self._forward = policy.forward
        self._local = threading.local()
        policy.forward = self.forward

    def forward(self, features: Any, navigation: Any) -> Any:
        """
        Runs the policy's forward for the replan that is planning on this thread.

        Args:
            features: the policy's input features.
            navigation: the policy's navigation conditioning.

        Returns:
            the predictions; outside a replan, those of the nominal decoder.
        """
        slot: _Slot | None = getattr(self._local, "slot", None)

        def run(refined: bool) -> Any:
            """Runs one forward; the swap is safe because the upstream driver serialises its forwards."""
            self._policy.planning_decoder = self._refined_decoder if refined else self._nominal_decoder
            try:
                return self._forward(features, navigation)
            finally:
                self._policy.planning_decoder = self._nominal_decoder

        if slot is None:
            return run(False)
        slot.predictions = slot.selector(run)
        return slot.predictions

    @contextlib.contextmanager
    def planning(self, selector: Selector) -> Iterator[_Slot]:
        """
        Marks this thread as planning one replan for the duration of the upstream _plan call.

        Args:
            selector: runs the forwards of the replan.

        Yields:
            the slot whose predictions are set by the forward.
        """
        slot = _Slot(selector)
        self._local.slot = slot
        try:
            yield slot
        finally:
            self._local.slot = None
