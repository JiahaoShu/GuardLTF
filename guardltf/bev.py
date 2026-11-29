# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Reading the planner's BEV map: raster geometry, off-road and agent maps, the ego footprint and the strip."""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Any, NamedTuple

import numpy as np

from guardltf.config import StripConfig

LOG = logging.getLogger(__name__)

_AGENT_LABELS = frozenset({"VEHICLE", "PERSON", "BICYCLE"})
_DRIVABLE_LAYERS = frozenset({"LANE", "LANE_GROUP", "INTERSECTION", "GENERIC_DRIVABLE", "CARPARK", "CROSSWALK"})


@dataclasses.dataclass(frozen=True)
class BevGeometry:
    """The BEV raster in the rig frame (rows are y, columns are x); the defaults are the LTF preset."""

    pixels_per_meter: float = 4.0
    min_x: float = 0.0
    min_y: float = -32.0
    height: int = 256
    width: int = 256
    num_classes: int = 7
    # Class indices that are not road: background, walkways, static objects.
    offroad_classes: tuple[int, ...] = (0, 2, 4)
    # Class indices of road users: vehicles, pedestrians.
    agent_classes: tuple[int, ...] = (5, 6)

    def column(self, x: Any) -> Any:
        """Fractional column of the rig-frame coordinate x; its floor is the cell."""
        return (x - self.min_x) * self.pixels_per_meter

    def row(self, y: Any) -> Any:
        """Fractional row of the rig-frame coordinate y; its floor is the cell."""
        return (y - self.min_y) * self.pixels_per_meter

    def cell_x(self, column: Any) -> Any:
        """The x of the centre of a column."""
        return self.min_x + (column + 0.5) / self.pixels_per_meter

    def cell_y(self, row: Any) -> Any:
        """The y of the centre of a row."""
        return self.min_y + (row + 0.5) / self.pixels_per_meter


class BevMaps(NamedTuple):
    """The two probability maps the decision layer reads, with their geometry."""

    offroad: np.ndarray
    agent: np.ndarray
    geometry: BevGeometry


def geometry_from_policy_config(policy_config: Any) -> BevGeometry:
    """
    Derives the raster geometry and the class roles from the planner's config.

    Args:
        policy_config: the policy config with its lidar_config and bev_semantic_config.

    Returns:
        the geometry; the LTF preset when the config cannot be read.
    """
    try:
        lidar = policy_config.lidar_config
        selected = policy_config.bev_semantic_config.selected_bev_semantic_classes
        offroad, agent = [0], []
        for label in sorted(selected):
            kind, layers = selected[label]
            names = {str(getattr(member, "name", member)).upper().split(".")[-1] for member in layers}
            if kind == "box":
                (agent if _AGENT_LABELS & names else offroad).append(int(label))
            elif kind == "polygon" and not _DRIVABLE_LAYERS & names:
                offroad.append(int(label))
        return BevGeometry(
            pixels_per_meter=float(lidar.bev_pixels_per_meter),
            min_x=float(lidar.bev_min_x_m),
            min_y=float(lidar.bev_min_y_m),
            height=int(lidar.bev_height_pixel),
            width=int(lidar.bev_width_pixel),
            num_classes=1 + len(selected),
            offroad_classes=tuple(offroad),
            agent_classes=tuple(agent),
        )
    except Exception as error:
        LOG.warning(f"BEV geometry not readable from the policy config ({type(error).__name__}: {error}); LTF preset")
        return BevGeometry()


def class_maps(bev_logits: Any, geometry: BevGeometry) -> BevMaps | None:
    """
    Turns one sample's BEV logits into the off-road and the agent probability map.

    Args:
        bev_logits: the logits (classes, height, width), a torch tensor or an array.
        geometry: the raster geometry the logits must match.

    Returns:
        the maps, or None when the logits do not have the geometry's shape.
    """
    shape = tuple(int(size) for size in bev_logits.shape)
    classes = geometry.offroad_classes + geometry.agent_classes
    if (
        len(shape) != 3
        or not geometry.offroad_classes
        or max(classes) >= shape[0]
        or shape != (geometry.num_classes, geometry.height, geometry.width)
    ):
        return None
    offroad, agent = list(geometry.offroad_classes), list(geometry.agent_classes)
    if hasattr(bev_logits, "detach"):
        import torch

        with torch.no_grad():
            probability = torch.softmax(bev_logits.detach().float(), dim=0)
            maps = torch.stack([probability[offroad].sum(0), probability[agent].sum(0)]).cpu().numpy()
        return BevMaps(maps[0], maps[1], geometry)
    logits = np.asarray(bev_logits, dtype=np.float64)
    exponent = np.exp(logits - logits.max(axis=0, keepdims=True))
    probability = exponent / exponent.sum(axis=0, keepdims=True)
    return BevMaps(probability[offroad].sum(0), probability[agent].sum(0), geometry)


def footprint(pad_m: float = 0.0) -> np.ndarray:
    """
    Samples the ego footprint (5.18 m by 2.30 m) in the rear-axle frame.

    Args:
        pad_m: padding of the footprint; a padded footprint also samples the front corners.

    Returns:
        the sample points (num_samples, 2).
    """
    if pad_m <= 0.0:
        xs, ys = np.array([-1.1, 0.0, 1.3, 2.6, 3.9]), np.array([-1.0, 0.0, 1.0])
        return np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)
    half_width = 1.125 + pad_m
    body = np.stack(
        np.meshgrid(np.array([-1.1, 0.0, 1.3, 2.6]), np.array([-half_width, 0.0, half_width]), indexing="ij"),
        -1,
    ).reshape(-1, 2)
    front = np.array([[4.0 + pad_m, y] for y in (-0.6, 0.0, 0.6)])
    corners = np.array([[3.6 + 0.7 * pad_m, side * (0.95 + 0.7 * pad_m)] for side in (-1.0, 1.0)])
    return np.vstack([body, front, corners])


def footprint_cells(
    knots: np.ndarray,
    foot: np.ndarray,
    geometry: BevGeometry,
    shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Places the footprint at every knot of a rig-frame path, heading along the chord from the previous knot.

    Args:
        knots: the path points (num_knots, 2); the rear axle (0, 0) precedes the first.
        foot: the footprint samples.
        geometry: the raster geometry.
        shape: the (height, width) of the map to read.

    Returns:
        the rows and columns (num_knots, num_samples) of the samples and whether each lies on the map.
    """
    points = np.vstack([[0.0, 0.0], knots])
    chords = np.diff(points, axis=0)
    yaw = np.arctan2(chords[:, 1], chords[:, 0])
    cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    x = points[1:, 0:1] + cos * foot[None, :, 0] - sin * foot[None, :, 1]
    y = points[1:, 1:2] + sin * foot[None, :, 0] + cos * foot[None, :, 1]
    col = np.floor(geometry.column(x)).astype(int)
    row = np.floor(geometry.row(y)).astype(int)
    inside = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    return row, col, inside


def footprint_risk(knots: np.ndarray, maps: BevMaps, num_knots: int, foot: np.ndarray) -> tuple[float, float]:
    """
    Reads the highest off-road and agent probability under the footprint along a path.

    Args:
        knots: the path points (num_points, 2) in the rig frame.
        maps: the BEV maps.
        num_knots: how many leading knots to read.
        foot: the footprint samples.

    Returns:
        the highest off-road probability and the highest agent probability; zeros when no sample is on the map.
    """
    row, col, inside = footprint_cells(knots[:num_knots], foot, maps.geometry, maps.offroad.shape)
    if not inside.any():
        return 0.0, 0.0
    return float(maps.offroad[row[inside], col[inside]].max()), float(maps.agent[row[inside], col[inside]].max())


def footprint_agent_per_knot(knots: np.ndarray, maps: BevMaps, num_knots: int, foot: np.ndarray) -> np.ndarray:
    """
    Reads the highest agent probability under the footprint at each knot alone.

    Args:
        knots: the path points (num_points, 2) in the rig frame.
        maps: the BEV maps.
        num_knots: how many leading knots to read.
        foot: the footprint samples.

    Returns:
        one probability per knot, 0 where no sample is on the map.
    """
    agent = maps.agent
    path = np.asarray(knots, dtype=np.float64)[:num_knots, :2]
    row, col, inside = footprint_cells(path, foot, maps.geometry, agent.shape)
    values = np.where(inside, agent[np.clip(row, 0, agent.shape[0] - 1), np.clip(col, 0, agent.shape[1] - 1)], 0.0)
    return values.max(axis=1) if values.size else np.zeros(len(row))


def _strip_cells(geometry: BevGeometry, strip: StripConfig) -> tuple[int, int, int]:
    """First column and the row range (end exclusive, not yet cut to the map) of the strip."""
    first_col = int(np.floor(geometry.column(strip.start_m)))
    first_row = int(np.floor(geometry.row(-strip.half_width_m)))
    end_row = int(np.floor(geometry.row(strip.half_width_m))) + 1
    return first_col, first_row, end_row


def strip_lead(agent: np.ndarray, geometry: BevGeometry, strip: StripConfig, length_m: float) -> float | None:
    """
    Finds the lead vehicle: the nearest occupied cell of the strip.

    Args:
        agent: the agent probability map.
        geometry: the raster geometry.
        strip: the strip.
        length_m: the length of the strip from its start.

    Returns:
        the distance of the lead from the rear axle in m (a cell centre), or None when the strip is free.
    """
    first_col, first_row, end_row = _strip_cells(geometry, strip)
    end_col = int(np.floor(geometry.column(strip.start_m + length_m)))
    first_col, end_col = max(first_col, 0), min(end_col, agent.shape[1])
    first_row, end_row = max(first_row, 0), min(end_row, agent.shape[0])
    if end_col <= first_col or end_row <= first_row:
        return None
    cells = np.asarray(agent[first_row:end_row, first_col:end_col], dtype=np.float64)
    occupied = np.nonzero((cells >= strip.probability).any(axis=0))[0]
    if occupied.size == 0:
        return None
    return float(geometry.cell_x(first_col + int(occupied[0])))


def vehicle_beside(
    agent: np.ndarray,
    geometry: BevGeometry,
    strip: StripConfig,
    start_m: float,
    end_m: float,
    half_width_m: float,
) -> tuple[float, float, float] | None:
    """
    Finds a vehicle in the box around the car, without the cells of the strip.

    Args:
        agent: the agent probability map.
        geometry: the raster geometry.
        strip: the strip, whose cells (to the far edge of the map) are left out.
        start_m: where the box starts, in m ahead of the rear axle.
        end_m: where it ends.
        half_width_m: its half width.

    Returns:
        the (x, y, probability) of the occupied cell nearest to the car's axis, or None when the box is free.
    """
    agent = np.asarray(agent, dtype=np.float64)
    first_col = max(int(math.ceil(geometry.column(start_m) - 0.5 - 1e-9)), 0)
    end_col = min(int(math.floor(geometry.column(end_m) - 0.5 + 1e-9)) + 1, int(agent.shape[1]))
    first_row = max(int(math.ceil(geometry.row(-half_width_m) - 0.5 - 1e-9)), 0)
    end_row = min(int(math.floor(geometry.row(half_width_m) - 0.5 + 1e-9)) + 1, int(agent.shape[0]))
    if end_col <= first_col or end_row <= first_row:
        return None
    occupied = agent[first_row:end_row, first_col:end_col] >= strip.probability
    strip_col, strip_row, strip_end_row = _strip_cells(geometry, strip)
    occupied[max(strip_row - first_row, 0) : max(strip_end_row - first_row, 0), max(strip_col - first_col, 0) :] = False
    rows, cols = np.nonzero(occupied)
    if rows.size == 0:
        return None
    xs = geometry.cell_x(cols + first_col)
    ys = geometry.cell_y(rows + first_row)
    probabilities = agent[rows + first_row, cols + first_col]
    distance = np.hypot(xs - np.clip(xs, 0.0, strip.start_m), ys)
    nearest = int(np.lexsort((-probabilities, np.round(distance, 6)))[0])
    return float(xs[nearest]), float(ys[nearest]), float(probabilities[nearest])
