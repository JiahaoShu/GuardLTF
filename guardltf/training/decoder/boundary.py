# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Signed distance to the drivable-area boundary and the margin of the planned vehicle footprint.

The drivable area is a set of polygon rings (exteriors and holes). Its signed distance is positive inside and
negative outside. A label raster holds that distance at the cell centres of a window in the ego frame of a frame
(origin at the rear axle, x forward, y left, metres), stored as int8 in steps of 2.5 cm. The margin of a plan pose is
the smallest signed distance over 83 sample points of the vehicle footprint; a negative margin means that the
footprint has left the drivable area.

The constants of the plans and of the hinges at the top of this module are shared by the other modules.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

PLAN_STEPS = 64  # poses of one plan
PLAN_STEP_S = 0.1  # s between two plan steps; step k (0-based) lies (k + 1) * 0.1 s after the replan
STEPS_3S = 30  # plan steps up to 3 s
STEPS_4S = 40  # plan steps up to 4 s, the reach of both hinges
MOVING_SPEED_MPS = 1.0  # m/s; the hinges are off on rows whose ego speed is below it
SERVED_SWITCH_MPS = 8.0  # m/s; the driver serves the action plan below this speed and the path plan from it
ACTIVE_BAND_M = 0.20  # m; a row is hinge-active when the public plan comes closer than margin + band

EGO_LENGTH_M = 5.176  # m; footprint of the ego vehicle in the simulator's scorer
EGO_WIDTH_M = 2.297  # m
REAR_AXLE_TO_CENTER_M = 1.461  # m; the footprint centre lies this far ahead of the rear axle
RASTER_STEP_M = 0.025  # m per int8 step of a stored raster
RASTER_CLIP_M = 3.175  # m; stored distances are clipped to +-127 steps


@dataclasses.dataclass(frozen=True)
class RasterWindow:
    """Label raster in the ego frame; cell (r, c) has its centre at (min_x + (c + 0.5) res, min_y + (r + 0.5) res).

    Args:
        res: Cell size in metres.
        min_x: Lower x edge of the window in metres.
        min_y: Lower y edge of the window in metres.
        width: Number of columns (x direction).
        height: Number of rows (y direction).
    """

    res: float = 0.2
    min_x: float = -8.0
    min_y: float = -24.0
    width: int = 480
    height: int = 240

    def centres(self) -> np.ndarray:
        """Cell centres.

        Returns:
            Array (height, width, 2) of x, y in metres.
        """
        xs = self.min_x + (np.arange(self.width) + 0.5) * self.res
        ys = self.min_y + (np.arange(self.height) + 0.5) * self.res
        grid_x, grid_y = np.meshgrid(xs, ys)
        return np.stack([grid_x, grid_y], axis=-1)


WINDOW = RasterWindow()  # x from -8 to 88 m, y from -24 to 24 m


def ring_segments(rings: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Edges of polygon rings.

    Args:
        rings: Rings (n_i, 2); a repeated closing vertex is dropped, rings with fewer than three vertices are skipped.

    Returns:
        Start points and end points of all edges, each (S, 2).
    """
    starts, ends = [], []
    for ring in rings:
        ring = np.asarray(ring, dtype=np.float64)[:, :2]
        if len(ring) >= 2 and np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        if len(ring) < 3:
            continue
        starts.append(ring)
        ends.append(np.roll(ring, -1, axis=0))
    if not starts:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(starts), np.concatenate(ends)


def inside_even_odd(points: np.ndarray, rings: Sequence[np.ndarray]) -> np.ndarray:
    """Even-odd point-in-area test over all rings.

    Args:
        points: Points (..., 2).
        rings: Rings of the area, exteriors and holes.

    Returns:
        Boolean array (...), True inside the area.
    """
    pts = np.asarray(points, dtype=np.float64)
    flat = pts.reshape(-1, 2)
    starts, ends = ring_segments(rings)
    inside = np.zeros(len(flat), dtype=bool)
    for (ax, ay), (bx, by) in zip(starts, ends, strict=True):
        crosses = (ay > flat[:, 1]) != (by > flat[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = ax + (flat[:, 1] - ay) * (bx - ax) / (by - ay)
        inside ^= crosses & (flat[:, 0] < x_cross)
    return inside.reshape(pts.shape[:-1])


def distance_to_boundary(points: np.ndarray, rings: Sequence[np.ndarray], chunk: int = 4096) -> np.ndarray:
    """Unsigned distance to the nearest ring edge.

    Args:
        points: Points (..., 2).
        rings: Rings of the area.
        chunk: Points per evaluation block.

    Returns:
        Distances (...) in metres; infinity without any edge.
    """
    pts = np.asarray(points, dtype=np.float64)
    flat = pts.reshape(-1, 2)
    starts, ends = ring_segments(rings)
    if len(starts) == 0:
        return np.full(pts.shape[:-1], np.inf)
    edge = ends - starts
    edge_sq = np.maximum((edge * edge).sum(-1), 1e-18)
    out = np.empty(len(flat))
    for s in range(0, len(flat), chunk):
        q = flat[s : s + chunk, None, :]
        t = np.clip(((q - starts) * edge).sum(-1) / edge_sq, 0.0, 1.0)
        d = q - (starts + t[..., None] * edge)
        out[s : s + chunk] = np.sqrt((d * d).sum(-1).min(-1))
    return out.reshape(pts.shape[:-1])


def signed_distance(points: np.ndarray, rings: Sequence[np.ndarray]) -> np.ndarray:
    """Exact signed distance to the area boundary.

    Args:
        points: Points (..., 2).
        rings: Rings of the area.

    Returns:
        Distances (...), positive inside the area and negative outside.
    """
    dist = distance_to_boundary(points, rings)
    return np.where(inside_even_odd(points, rings), dist, -dist)


def inside_by_scanline(rings: Sequence[np.ndarray], window: RasterWindow) -> np.ndarray:
    """Even-odd inside flags at all cell centres of a window, one scanline per row.

    Args:
        rings: Rings of the area in the window's frame.
        window: The raster window.

    Returns:
        Boolean array (height, width).
    """
    starts, ends = ring_segments(rings)
    centres = window.centres()
    out = np.zeros((window.height, window.width), dtype=bool)
    xs = centres[0, :, 0]
    for r in range(window.height):
        y = centres[r, 0, 1]
        crosses = (starts[:, 1] > y) != (ends[:, 1] > y)
        if not crosses.any():
            continue
        a, b = starts[crosses], ends[crosses]
        x_cross = np.sort(a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
        right = len(x_cross) - np.searchsorted(x_cross, xs, side="right")
        out[r] = (right % 2) == 1
    return out


def signed_distance_raster(
    rings: Sequence[np.ndarray], window: RasterWindow = WINDOW, tile: int = 20, clip: float = RASTER_CLIP_M
) -> np.ndarray:
    """Signed distance at the cell centres of a window, clipped to the stored range.

    Per tile only the edges within ``clip`` of the tile are measured; the sign comes from the scanline test. The
    result equals ``np.clip(signed_distance(window.centres(), rings), -clip, clip)``.

    Args:
        rings: Rings of the drivable area in the window's frame.
        window: The raster window.
        tile: Tile edge in cells.
        clip: Largest absolute distance in metres.

    Returns:
        Array (height, width) of float64 distances.
    """
    starts, ends = ring_segments(rings)
    inside = inside_by_scanline(rings, window)
    centres = window.centres()
    dist = np.full((window.height, window.width), clip)
    if len(starts):
        low = np.minimum(starts, ends) - clip
        high = np.maximum(starts, ends) + clip
        edge = ends - starts
        edge_sq = np.maximum((edge * edge).sum(-1), 1e-18)
        for r0 in range(0, window.height, tile):
            for c0 in range(0, window.width, tile):
                block = centres[r0 : r0 + tile, c0 : c0 + tile]
                q = block.reshape(-1, 2)
                q_low, q_high = q.min(0), q.max(0)
                near = (high[:, 0] >= q_low[0]) & (low[:, 0] <= q_high[0])
                near &= (high[:, 1] >= q_low[1]) & (low[:, 1] <= q_high[1])
                if not near.any():
                    continue
                a, ab, ab_sq = starts[near], edge[near], edge_sq[near]
                t = np.clip(((q[:, None, :] - a) * ab).sum(-1) / ab_sq, 0.0, 1.0)
                d = q[:, None, :] - (a + t[..., None] * ab)
                nearest = np.minimum(np.sqrt((d * d).sum(-1).min(-1)), clip)
                dist[r0 : r0 + block.shape[0], c0 : c0 + block.shape[1]] = nearest.reshape(block.shape[:2])
    return np.where(inside, dist, -dist)


def encode_raster(distance: np.ndarray) -> np.ndarray:
    """Quantise signed distances to the stored int8 format.

    Args:
        distance: Signed distances in metres.

    Returns:
        int8 array of the same shape, in steps of ``RASTER_STEP_M``.
    """
    return np.clip(np.round(np.asarray(distance) / RASTER_STEP_M), -127, 127).astype(np.int8)


def decode_raster(stored: np.ndarray) -> np.ndarray:
    """Signed distances of a stored raster.

    Args:
        stored: int8 raster.

    Returns:
        float32 distances in metres.
    """
    return np.asarray(stored, dtype=np.float32) * RASTER_STEP_M


def footprint_template(edge_step: float = 0.25, interior: tuple[int, int] = (7, 3)) -> np.ndarray:
    """Sample points of the vehicle footprint in the frame of its centre.

    The four edges are sampled every ``edge_step`` metres at most and an interior lattice is added, so that a
    boundary corner that enters through the middle of an edge is seen as well.

    Args:
        edge_step: Largest spacing of the samples on an edge in metres.
        interior: Number of interior lattice points along the length and the width.

    Returns:
        Array (P, 2); 83 points with the default arguments.
    """
    half_l, half_w = EGO_LENGTH_M / 2, EGO_WIDTH_M / 2
    corners = ((-half_l, -half_w), (half_l, -half_w), (half_l, half_w), (-half_l, half_w))
    pts = []
    for i, (x0, y0) in enumerate(corners):
        x1, y1 = corners[(i + 1) % 4]
        n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / edge_step))
        for j in range(n):
            f = j / n
            pts.append((x0 + f * (x1 - x0), y0 + f * (y1 - y0)))
    nx, ny = interior
    for i in range(nx):
        for j in range(ny):
            pts.append((-half_l + (i + 1) * 2 * half_l / (nx + 1), -half_w + (j + 1) * 2 * half_w / (ny + 1)))
    return np.asarray(pts, dtype=np.float64)


def footprint_points(poses: np.ndarray, template: np.ndarray | None = None) -> np.ndarray:
    """Footprint sample points of plan poses.

    Args:
        poses: Rear-axle poses (..., 3) as x, y, yaw in the ego frame of the frame.
        template: Sample points from ``footprint_template``; built when omitted.

    Returns:
        Points (..., P, 2) in the same frame.
    """
    tmpl = footprint_template() if template is None else template
    poses = np.asarray(poses, dtype=np.float64)
    cos, sin = np.cos(poses[..., 2]), np.sin(poses[..., 2])
    cx = poses[..., 0] + REAR_AXLE_TO_CENTER_M * cos
    cy = poses[..., 1] + REAR_AXLE_TO_CENTER_M * sin
    px = cx[..., None] + cos[..., None] * tmpl[:, 0] - sin[..., None] * tmpl[:, 1]
    py = cy[..., None] + sin[..., None] * tmpl[:, 0] + cos[..., None] * tmpl[:, 1]
    return np.stack([px, py], axis=-1)


def bilinear(grid: np.ndarray, window: RasterWindow, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear interpolation of a raster at points of its frame.

    Args:
        grid: Raster (height, width) of distances in metres.
        window: The raster window.
        xy: Points (..., 2).

    Returns:
        Interpolated values (...) and a flag (...) that is False outside the hull of the cell centres.
    """
    xy = np.asarray(xy, np.float64)
    u = (xy[..., 0] - window.min_x) / window.res - 0.5
    v = (xy[..., 1] - window.min_y) / window.res - 0.5
    valid = (u >= 0) & (u <= window.width - 1) & (v >= 0) & (v <= window.height - 1)
    u = np.clip(u, 0, window.width - 1 - 1e-9)
    v = np.clip(v, 0, window.height - 1 - 1e-9)
    c0 = np.minimum(np.floor(u).astype(int), window.width - 2)
    r0 = np.minimum(np.floor(v).astype(int), window.height - 2)
    fu, fv = u - c0, v - r0
    g = np.asarray(grid, dtype=np.float64)
    top = g[r0, c0] * (1 - fu) * (1 - fv) + g[r0, c0 + 1] * fu * (1 - fv)
    value = top + g[r0 + 1, c0] * (1 - fu) * fv + g[r0 + 1, c0 + 1] * fu * fv
    return value, valid


def footprint_margin(
    poses: np.ndarray, grid: np.ndarray, window: RasterWindow = WINDOW
) -> tuple[np.ndarray, np.ndarray]:
    """Margin of plan poses on one raster: the smallest signed distance over the footprint samples.

    Args:
        poses: Rear-axle poses (..., 3).
        grid: Raster (height, width) of distances in metres.
        window: The raster window.

    Returns:
        Margins (...) and a flag (...) that is True when every sample lies inside the window.
    """
    value, valid = bilinear(grid, window, footprint_points(poses))
    return value.min(-1), valid.all(-1)


def world_to_ego(xy: np.ndarray, pose: Sequence[float]) -> np.ndarray:
    """Map points into the ego frame of a pose.

    Args:
        xy: Points (..., 2) in the world frame (or the local frame of a simulated scene).
        pose: Rear-axle pose x, y, yaw in that frame.

    Returns:
        Points (..., 2) in the ego frame.
    """
    cos, sin = math.cos(pose[2]), math.sin(pose[2])
    d = np.asarray(xy, np.float64)[..., :2] - np.asarray(pose[:2], np.float64)
    return np.stack([cos * d[..., 0] + sin * d[..., 1], -sin * d[..., 0] + cos * d[..., 1]], -1)


def window_corners_world(
    pose: Sequence[float], window: RasterWindow = WINDOW, pad: float = RASTER_CLIP_M + 1.0
) -> np.ndarray:
    """World corners of the raster window of a pose, grown by a pad.

    Edges farther away than the clip distance never change a stored raster, so the drivable area may be clipped to
    this polygon before the distances are computed.

    Args:
        pose: Rear-axle pose x, y, yaw in the world frame.
        window: The raster window.
        pad: Growth of the window on every side in metres.

    Returns:
        Corners (4, 2) in the world frame.
    """
    x0, x1 = window.min_x - pad, window.min_x + window.width * window.res + pad
    y0, y1 = window.min_y - pad, window.min_y + window.height * window.res + pad
    local = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    cos, sin = math.cos(pose[2]), math.sin(pose[2])
    return np.stack(
        [pose[0] + cos * local[:, 0] - sin * local[:, 1], pose[1] + sin * local[:, 0] + cos * local[:, 1]], -1
    )


def raster_label(rings_world: Sequence[np.ndarray], pose: Sequence[float], window: RasterWindow = WINDOW) -> np.ndarray:
    """Stored label raster of one frame.

    Args:
        rings_world: Rings of the drivable area in the world frame.
        pose: Rear-axle pose x, y, yaw of the frame in the world frame.
        window: The raster window.

    Returns:
        int8 raster (height, width).
    """
    rings = [world_to_ego(np.asarray(r, np.float64)[:, :2], pose) for r in rings_world]
    return encode_raster(signed_distance_raster(rings, window))


def on_road_at_start(rasters: np.ndarray, window: RasterWindow = WINDOW) -> np.ndarray:
    """Whether the footprint centre of the ego vehicle lies on the drivable area at the time of the frame.

    Args:
        rasters: Stored rasters (N, height, width) or one raster (height, width).
        window: The raster window.

    Returns:
        Boolean array (N,).
    """
    g = np.asarray(rasters)
    if g.ndim == 2:
        g = g[None]
    u = (REAR_AXLE_TO_CENTER_M - window.min_x) / window.res - 0.5
    v = (0.0 - window.min_y) / window.res - 0.5
    c0, r0 = int(np.floor(u)), int(np.floor(v))
    fu, fv = u - c0, v - r0

    def cell(r: int, c: int) -> np.ndarray:
        return g[:, r, c].astype(np.float64) * RASTER_STEP_M

    top = cell(r0, c0) * (1 - fu) * (1 - fv) + cell(r0, c0 + 1) * fu * (1 - fv)
    value = top + cell(r0 + 1, c0) * (1 - fu) * fv + cell(r0 + 1, c0 + 1) * fu * fv
    return value >= 0.0


def plan_margins(
    plans: np.ndarray, rasters: np.ndarray, window: RasterWindow = WINDOW, steps: int = PLAN_STEPS
) -> np.ndarray:
    """Margins of plans on the rasters of their own frames.

    Args:
        plans: Plans (N, >= steps, 3) of rear-axle poses; non-finite poses are allowed.
        rasters: Stored int8 rasters (N, height, width).
        window: The raster window.
        steps: Number of plan steps to evaluate.

    Returns:
        float32 margins (N, steps); NaN where a pose is not finite or a footprint sample leaves the window.
    """
    plans = np.asarray(plans, np.float64)
    out = np.full((len(plans), steps), np.nan, np.float32)
    for i in range(len(plans)):
        plan = plans[i, :steps]
        finite = np.isfinite(plan).all(-1)
        if not finite.any():
            continue
        margin, valid = footprint_margin(np.where(finite[:, None], plan, 0.0), decode_raster(rasters[i]), window)
        out[i] = np.where(valid & finite, margin, np.nan)
    return out


def min_over_steps(margins: np.ndarray, steps: int) -> np.ndarray:
    """Smallest margin over the first plan steps, ignoring undefined steps.

    Args:
        margins: Margins (N, K) with NaN for undefined steps.
        steps: Number of leading plan steps to read.

    Returns:
        Array (N,); NaN when none of the steps is defined.
    """
    x = np.asarray(margins, np.float64)[:, :steps]
    defined = np.isfinite(x).any(1)
    return np.where(defined, np.nanmin(np.where(np.isfinite(x), x, np.inf), 1), np.nan)


def footprint_points_torch(poses: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
    """Differentiable footprint sample points of plan poses.

    Args:
        poses: Rear-axle poses (..., 3).
        template: Sample points (P, 2) from ``footprint_template``.

    Returns:
        Points (..., P, 2).
    """
    import torch

    cos, sin = torch.cos(poses[..., 2]), torch.sin(poses[..., 2])
    cx = poses[..., 0] + REAR_AXLE_TO_CENTER_M * cos
    cy = poses[..., 1] + REAR_AXLE_TO_CENTER_M * sin
    tx, ty = template[:, 0], template[:, 1]
    px = cx[..., None] + cos[..., None] * tx - sin[..., None] * ty
    py = cy[..., None] + sin[..., None] * tx + cos[..., None] * ty
    return torch.stack([px, py], dim=-1)


def bilinear_torch(grid: torch.Tensor, window: RasterWindow, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear interpolation of a batch of rasters; the gradient flows into the points.

    Args:
        grid: Rasters (B, height, width) of distances in metres.
        window: The raster window.
        xy: Points (B, ..., 2).

    Returns:
        Interpolated values (B, ...) and a flag (B, ...) that is False outside the hull of the cell centres.
    """
    import torch

    batch = grid.shape[0]
    u = (xy[..., 0] - window.min_x) / window.res - 0.5
    v = (xy[..., 1] - window.min_y) / window.res - 0.5
    valid = (u >= 0) & (u <= window.width - 1) & (v >= 0) & (v <= window.height - 1)
    u = u.clamp(0, window.width - 1)
    v = v.clamp(0, window.height - 1)
    c0 = u.detach().floor().long().clamp(max=window.width - 2)
    r0 = v.detach().floor().long().clamp(max=window.height - 2)
    fu, fv = u - c0, v - r0
    flat = grid.reshape(batch, -1)

    def cell(r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return torch.gather(flat, 1, (r * window.width + c).reshape(batch, -1)).reshape(u.shape)

    top = cell(r0, c0) * (1 - fu) * (1 - fv) + cell(r0, c0 + 1) * fu * (1 - fv)
    value = top + cell(r0 + 1, c0) * (1 - fu) * fv + cell(r0 + 1, c0 + 1) * fu * fv
    return value, valid


def plan_margins_torch(
    plans: torch.Tensor,
    rasters: torch.Tensor,
    template: torch.Tensor,
    softmin_m: float = 0.0,
    steps: int = STEPS_4S,
    window: RasterWindow = WINDOW,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable margins of a batch of plans.

    Args:
        plans: Plans (B, >= steps, 3) of rear-axle poses.
        rasters: Rasters (B, height, width) of distances in metres.
        template: Footprint sample points (P, 2).
        softmin_m: Temperature of the soft minimum over the samples; 0 takes the hard minimum.
        steps: Number of plan steps to evaluate.
        window: The raster window.

    Returns:
        Margins (B, steps) and a flag (B, steps) that is True where the pose is finite and inside the window.
    """
    import torch

    poses = plans[:, :steps]
    finite = torch.isfinite(poses).all(-1)
    safe = torch.where(finite[..., None], poses, torch.zeros_like(poses))
    value, inside = bilinear_torch(rasters, window, footprint_points_torch(safe, template))
    if softmin_m > 0:
        margin = -softmin_m * torch.logsumexp(-value / softmin_m, dim=-1)
    else:
        margin = value.min(dim=-1).values
    return margin, inside.all(dim=-1) & finite
