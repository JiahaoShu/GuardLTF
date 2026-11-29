# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Loss of the road-boundary-aware decoder: two distillation terms and two hinges.

    L = lambda_s L_state + lambda_l L_len + lambda_h L_h + lambda_a L_a

``L_state`` and ``L_len`` keep the end state of the flow and the arc length of the plan close to those of the frozen
public decoder. ``L_h`` is a hinge on the signed distance of the planned footprint to the drivable-area boundary,
``L_a`` a hinge on its distance to the boxes of other road users (final decoder only). The decoder emits two plan
representations (see ``planner.py``); the hinges act on the one the driver serves at the row's speed with weight 1
and on the other one with a smaller weight.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from guardltf.training.decoder.boundary import (
    PLAN_STEP_S,
    PLAN_STEPS,
    RASTER_STEP_M,
    SERVED_SWITCH_MPS,
    STEPS_4S,
    footprint_points_torch,
    plan_margins_torch,
)

if TYPE_CHECKING:
    import torch

    from guardltf.training.decoder.train import LossConfig

NO_BOX_DISTANCE_M = 1.0e3  # distance assigned to a plan step without any road-user box


def time_weights(
    steps: int = PLAN_STEPS, step_s: float = PLAN_STEP_S, full_s: float = 3.0, half_s: float = 4.0
) -> np.ndarray:
    """Weights w_k of the plan steps in both hinges.

    Args:
        steps: Number of plan steps.
        step_s: Time between two plan steps in seconds.
        full_s: Steps up to this time have weight 1.
        half_s: Steps after ``full_s`` and up to this time have weight 0.5; later steps have weight 0.

    Returns:
        Array (steps,) of weights.
    """
    t = (np.arange(steps) + 1) * step_s
    return np.where(t <= full_s + 1e-9, 1.0, np.where(t <= half_s + 1e-9, 0.5, 0.0))


def served_and_other(
    plan_actions: torch.Tensor, plan_on_path: torch.Tensor, speed: torch.Tensor, switch_mps: float = SERVED_SWITCH_MPS
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order the two plan representations by which one the driver serves.

    Args:
        plan_actions: Plans integrated from the predicted actions, (B, K, 3).
        plan_on_path: Plans of waypoints placed on the predicted path, (B, K, 3).
        speed: Ego speed per row in m/s, (B,) or (B, 1).
        switch_mps: Speed from which the path plan is served.

    Returns:
        The served plans and the other plans, each (B, K, 3).
    """
    import torch

    fast = (speed.reshape(-1) >= switch_mps)[:, None, None]
    return torch.where(fast, plan_on_path, plan_actions), torch.where(fast, plan_actions, plan_on_path)


def end_state_loss(
    state: torch.Tensor, reference: torch.Tensor, active: torch.Tensor, active_weight: float
) -> torch.Tensor:
    """Distillation of the normalised end state of the flow (L_state).

    Args:
        state: End states of the trained decoder, (B, ...) with S values per row.
        reference: End states of the public decoder, (B, S).
        active: Boolean (B,), True on hinge-active rows.
        active_weight: Row weight on hinge-active rows; other rows have weight 1.

    Returns:
        Weighted mean over the rows of the mean squared difference.
    """
    import torch

    weight = torch.where(active, torch.full_like(reference[:, 0], active_weight), torch.ones_like(reference[:, 0]))
    diff = state.float().reshape(state.shape[0], -1) - reference
    return ((diff * diff).mean(1) * weight).sum() / weight.sum()


def arc_lengths(plans: torch.Tensor, steps: int = STEPS_4S) -> torch.Tensor:
    """Cumulative path length of plans from the rear axle at the replan.

    Args:
        plans: Plans (B, >= steps, 3).
        steps: Number of plan steps.

    Returns:
        Arc lengths (B, steps) in metres.
    """
    import torch

    points = torch.cat([torch.zeros_like(plans[:, :1, :2]), plans[:, :steps, :2]], 1)
    return torch.cumsum(torch.linalg.norm(points[:, 1:] - points[:, :-1], dim=-1), 1)


def arc_length_loss(served: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Distillation of the arc length of the served plan over the first 4 s (L_len).

    Args:
        served: Served plans of the trained decoder, (B, K, 3).
        reference: Served plans of the public decoder, (B, K, 3).

    Returns:
        Mean squared difference of the arc lengths.
    """
    diff = arc_lengths(served) - arc_lengths(reference)
    return (diff * diff).mean()


def hinge(distance: torch.Tensor, margin_m: float, weights: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Weighted hinge over the plan steps of a batch.

    Args:
        distance: Signed distances d_k, (B, K).
        margin_m: Margin m.
        weights: Time weights w_k, broadcastable to (B, K).
        mask: Boolean (B, K); steps outside the mask count neither above nor below the fraction bar.

    Returns:
        ``sum w_k max(0, m - d_k) / sum w_k`` over the masked steps of the batch; 0 when the mask is empty.
    """
    import torch

    w = weights * mask.to(distance.dtype)
    return (torch.relu(margin_m - distance) * w).sum() / w.sum().clamp(min=1e-9)


def boundary_loss(
    served: torch.Tensor,
    other: torch.Tensor,
    rasters: torch.Tensor,
    allowed: torch.Tensor,
    template: torch.Tensor,
    cfg: LossConfig,
) -> torch.Tensor:
    """Hinge on the distance of the planned footprint to the drivable-area boundary (L_h).

    Args:
        served: Served plans, (B, K, 3).
        other: Plans of the other representation, (B, K, 3).
        rasters: Stored int8 label rasters of the rows, (B, height, width).
        allowed: Boolean (B,), rows on which the hinge may act.
        template: Footprint sample points (P, 2).
        cfg: Loss settings.

    Returns:
        The hinge of the served plans plus ``cfg.other_plan_weight`` times the hinge of the other plans.
    """
    import torch

    grid = rasters.float() * RASTER_STEP_M
    weights = torch.as_tensor(time_weights()[:STEPS_4S], dtype=torch.float32, device=served.device)[None]
    row = allowed[:, None]
    margin_s, valid_s = plan_margins_torch(served, grid, template, cfg.boundary_softmin_m, STEPS_4S)
    margin_o, valid_o = plan_margins_torch(other, grid, template, cfg.boundary_softmin_m, STEPS_4S)
    loss_served = hinge(margin_s, cfg.boundary_margin_m, weights, valid_s & row)
    return loss_served + cfg.other_plan_weight * hinge(margin_o, cfg.boundary_margin_m, weights, valid_o & row)


def point_box_distance(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Signed distance of points to oriented boxes.

    Args:
        points: Points (..., 2).
        boxes: Boxes (..., 5) as centre x, centre y, yaw, half length, half width; broadcast against the points.

    Returns:
        Distances (...), negative inside a box.
    """
    import torch

    dx, dy = points[..., 0] - boxes[..., 0], points[..., 1] - boxes[..., 1]
    cos, sin = torch.cos(boxes[..., 2]), torch.sin(boxes[..., 2])
    qx = torch.abs(cos * dx + sin * dy) - boxes[..., 3]
    qy = torch.abs(-sin * dx + cos * dy) - boxes[..., 4]
    zero = torch.zeros((), dtype=points.dtype, device=points.device)
    outside = torch.sqrt(torch.maximum(qx, zero) ** 2 + torch.maximum(qy, zero) ** 2 + 1e-18)
    return outside + torch.minimum(torch.maximum(qx, qy), zero)


def road_user_distance(
    plans: torch.Tensor, boxes: torch.Tensor, template: torch.Tensor, softmin_m: float
) -> torch.Tensor:
    """Distance of the planned footprint to the nearest road-user box at every plan step.

    Args:
        plans: Plans (B, K, 3) of rear-axle poses.
        boxes: Boxes of the road users at the times of the plan steps, (B, K, J, 5), NaN-padded.
        template: Footprint sample points (P, 2).
        softmin_m: Temperature of the soft minimum over the samples; 0 takes the hard minimum.

    Returns:
        Distances (B, K); ``NO_BOX_DISTANCE_M`` where a step has no box.
    """
    import torch

    points = footprint_points_torch(plans, template)
    finite = torch.isfinite(boxes).all(-1)
    safe = torch.nan_to_num(boxes, nan=0.0, posinf=0.0, neginf=0.0)
    dist = point_box_distance(points[:, :, None, :, :], safe[:, :, :, None, :])
    far = torch.full((), NO_BOX_DISTANCE_M, dtype=dist.dtype, device=dist.device)
    dist = torch.where(finite[..., None], dist, far).amin(2)
    dist = torch.where(finite.any(-1)[..., None], dist, far)
    if softmin_m > 0:
        low = dist.amin(-1, keepdim=True).detach()
        return (low - softmin_m * torch.log(torch.exp(-(dist - low) / softmin_m).sum(-1, keepdim=True)))[..., 0]
    return dist.amin(-1)


def road_user_hinge(
    plans: torch.Tensor,
    boxes: torch.Tensor,
    hinge_on: torch.Tensor,
    template: torch.Tensor,
    margin_m: float,
    softmin_m: float,
) -> torch.Tensor:
    """Hinge that keeps the planned footprint a margin away from other road users.

    Unlike the boundary hinge, every row is normalised by the fixed sum of the time weights, so a row with one
    violating step counts less than a row that violates at every step.

    Args:
        plans: Plans (B, K, 3) of rear-axle poses.
        boxes: Road-user boxes (B, K, J, 5), NaN-padded.
        hinge_on: Boolean (B, K), plan steps on which the hinge may act.
        template: Footprint sample points (P, 2).
        margin_m: Margin m_a.
        softmin_m: Temperature of the soft minimum over the footprint samples.

    Returns:
        Mean over the rows of ``sum_k w_k max(0, m_a - d_k) / sum_k w_k``.
    """
    import torch

    dist = road_user_distance(plans, boxes, template, softmin_m)
    weights = torch.as_tensor(time_weights(plans.shape[1]), dtype=dist.dtype, device=dist.device)
    on = hinge_on & torch.isfinite(boxes).all(-1).any(-1)
    per_row = (torch.relu(margin_m - dist) * weights[None, :] * on.to(dist.dtype)).sum(1)
    return (per_row / weights.sum().clamp(min=1e-9)).mean()


def decoder_loss(
    output: Mapping[str, torch.Tensor],
    reference: Mapping[str, torch.Tensor],
    row: Mapping[str, torch.Tensor],
    template: torch.Tensor,
    cfg: LossConfig,
    road_users: Mapping[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Total loss of one batch.

    Args:
        output: Decoder output with ``end_state``, ``plan_actions`` (B, K, 3) and ``plan_on_path`` (B, K, 3).
        reference: The same three tensors of the frozen public decoder (``end_state`` flattened to (B, S)).
        row: Per-row tensors: ``raster`` (B, H, W) int8, ``speed`` (B,), ``allowed`` (B,) and ``active`` (B,) bool.
        template: Footprint sample points (P, 2), float32.
        cfg: Loss settings.
        road_users: For the rollout rows, which are the last rows of the batch: ``boxes`` (R, K, J, 5) and
            ``hinge_on`` (R, K). None without rollout rows.

    Returns:
        The loss and its unweighted terms ``end_state``, ``arc_length``, ``boundary`` and, with road users,
        ``road_user`` as floats.
    """
    import torch

    speed = row["speed"]
    served, other = served_and_other(output["plan_actions"].float(), output["plan_on_path"].float(), speed)
    served_ref, _ = served_and_other(reference["plan_actions"], reference["plan_on_path"], speed)
    state = end_state_loss(output["end_state"], reference["end_state"], row["active"], cfg.active_end_state_weight)
    length = arc_length_loss(served, served_ref)
    boundary = torch.zeros((), device=state.device)
    if cfg.boundary_weight > 0:
        boundary = boundary_loss(served, other, row["raster"], row["allowed"], template, cfg)
    total = cfg.end_state_weight * state + cfg.arc_length_weight * length + cfg.boundary_weight * boundary
    parts = {"end_state": float(state.detach()), "arc_length": float(length.detach())}
    parts["boundary"] = float(boundary.detach())
    if road_users is not None and cfg.road_user_weight > 0:
        first = served.shape[0] - road_users["boxes"].shape[0]
        args = (road_users["boxes"], road_users["hinge_on"], template, cfg.road_user_margin_m, cfg.road_user_softmin_m)
        users = road_user_hinge(served[first:], *args) + cfg.other_plan_weight * road_user_hinge(other[first:], *args)
        total = total + cfg.road_user_weight * users
        parts["road_user"] = float(users.detach())
    return total, parts
