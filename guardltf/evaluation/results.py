# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Per-scene results of AlpaSim closed-loop runs, scene lists and scene ids.

AlpaSim writes one ``aggregate/results-summary.json`` per run. Its ``rollouts`` list has one entry per rollout; the
fields read here are

* ``clipgt_id``: the scene id, ``<nuPlan log name>-<16 hex digits>``;
* ``rollout_id``: the unique id of the rollout;
* ``score``: the scene score in [0, 1];
* ``failure_reason``: the hard failure that set the score to zero, or the error that stopped the rollout;
* ``metrics.offroad``, ``metrics.collision_at_fault``, ``metrics.offroad_or_collision_at_fault``: event flags (> 0 if
  the event happened);
* ``metrics.dist_traveled_m``: the distance driven in the scene.

A result is *valid* if it has a score and an ``offroad`` metric. The simulator rejects a few scenes before the rollout
starts (their route fails its sanity check); these have a score of zero and no metrics, and they are not valid.

A nuPlan log name is ``<date and time>_veh-<vehicle>_<start>_<end>``, for example
``2021.05.25.14.24.08_veh-25_00934_01067``. One drive of one vehicle is stored as several such log files; we call the
drive a *recording session* and identify it by ``<date and time>_veh-<vehicle>``.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

SUMMARY_NAME = "results-summary.json"


@dataclasses.dataclass(frozen=True)
class SceneResult:
    """The result of one scene in one run."""

    scene_id: str
    rollout_id: str | None
    score: float | None  # scene score in [0, 1]; None if the run has no score for the scene
    valid: bool  # the rollout was simulated and scored
    off_road: bool  # the car left the drivable area
    at_fault_collision: bool  # front or lateral collision of the car
    incident: bool  # off-road exit or at-fault collision
    distance_m: float  # distance driven in the scene
    failure_reason: str | None

    @property
    def corridor_exit(self) -> bool:
        """True if the score is zero without an incident: the car left the corridor around the human path."""
        return self.valid and self.score == 0.0 and not self.incident


def _number(value: Any) -> float | None:
    """Return ``value`` as a float, or None if it is missing or not a number."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _flag(metrics: Mapping[str, Any], name: str) -> bool:
    """Return True if the event metric ``name`` is present and positive."""
    return (_number(metrics.get(name)) or 0.0) > 0.0


def parse_rollout(rollout: Mapping[str, Any]) -> SceneResult | None:
    """Convert one entry of ``rollouts`` into a scene result.

    Args:
        rollout: One entry of the ``rollouts`` list of a results summary.

    Returns:
        The scene result, or None if the entry has no scene id.
    """
    scene_id = rollout.get("clipgt_id")
    if not scene_id:
        return None
    metrics = rollout.get("metrics") or {}
    score = _number(rollout.get("score"))
    off_road = _flag(metrics, "offroad")
    at_fault = _flag(metrics, "collision_at_fault")
    if "offroad_or_collision_at_fault" in metrics:
        incident = _flag(metrics, "offroad_or_collision_at_fault")
    else:
        incident = off_road or at_fault
    return SceneResult(
        scene_id=scene_id,
        rollout_id=rollout.get("rollout_id"),
        score=score,
        valid=score is not None and "offroad" in metrics,
        off_road=off_road,
        at_fault_collision=at_fault,
        incident=incident,
        distance_m=_number(metrics.get("dist_traveled_m")) or 0.0,
        failure_reason=rollout.get("failure_reason"),
    )


def find_summaries(path: str | Path) -> list[Path]:
    """Resolve a run to its results summaries.

    Args:
        path: A results summary (any ``.json`` file), a run directory with ``aggregate/results-summary.json``, or a
            directory of parts ``part*/aggregate/results-summary.json`` as written by ``run_closed_loop.sh``.

    Returns:
        The summary files, sorted by path.

    Raises:
        FileNotFoundError: If no results summary is found.
    """
    path = Path(path)
    if path.is_file():
        return [path]
    direct = path / "aggregate" / SUMMARY_NAME
    if direct.is_file():
        return [direct]
    parts = sorted(path.glob(f"part*/aggregate/{SUMMARY_NAME}"))
    if not parts:
        raise FileNotFoundError(f"no {SUMMARY_NAME} under {path}")
    return parts


def read_summary(path: str | Path) -> dict[str, SceneResult]:
    """Read one results summary.

    Args:
        path: The ``results-summary.json`` file.

    Returns:
        The scene results by scene id. If a scene has several rollouts, the last one is kept.
    """
    with open(path, encoding="utf-8") as handle:
        summary = json.load(handle)
    results = {}
    for rollout in summary.get("rollouts", []):
        result = parse_rollout(rollout)
        if result is not None:
            results[result.scene_id] = result
    return results


def load_runs(paths: Iterable[str | Path]) -> dict[str, SceneResult]:
    """Read the results of one configuration from one or several runs.

    Args:
        paths: Summary files or run directories (see ``find_summaries``). A scene that occurs in several runs takes
            the result of the last one, so a partial re-run can be listed after the run it replaces.

    Returns:
        The scene results by scene id.
    """
    results: dict[str, SceneResult] = {}
    for path in paths:
        for summary in find_summaries(path):
            results.update(read_summary(summary))
    return results


def read_scene_list(path: str | Path) -> list[str]:
    """Read a scene list: one scene id per line; blank lines and lines starting with ``#`` are skipped.

    Args:
        path: The text file.

    Returns:
        The scene ids in file order.
    """
    scene_ids = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("#"):
                scene_ids.append(line.split()[0])
    return scene_ids


def valid_scenes(scene_ids: Iterable[str], *configurations: Mapping[str, SceneResult]) -> list[str]:
    """Select the scenes with a valid result in every configuration.

    Comparisons are paired, so every configuration is read on the same scenes.

    Args:
        scene_ids: The candidate scene ids, for example a scene list.
        *configurations: The scene results of each configuration.

    Returns:
        The sorted ids of the scenes that are valid in all configurations.
    """
    return sorted(
        scene_id
        for scene_id in set(scene_ids)
        if all(scene_id in results and results[scene_id].valid for results in configurations)
    )


def log_of(scene_id: str) -> str:
    """Return the nuPlan log name of a scene.

    Args:
        scene_id: A scene id, ``<nuPlan log name>-<16 hex digits>``.

    Returns:
        The log name, for example ``2021.05.25.14.24.08_veh-25_00934_01067``.
    """
    log, separator, _ = scene_id.rpartition("-")
    if not separator or not log:
        raise ValueError(f"not a scene id: {scene_id!r}")
    return log


def session_of(scene_id: str) -> str:
    """Return the recording session of a scene: the log name without its ``_<start>_<end>`` suffix.

    Args:
        scene_id: A scene id, ``<nuPlan log name>-<16 hex digits>``.

    Returns:
        The session, for example ``2021.05.25.14.24.08_veh-25``.
    """
    parts = log_of(scene_id).rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(f"not a scene id: {scene_id!r}")
    return parts[0]
