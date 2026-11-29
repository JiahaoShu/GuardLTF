# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The metrics of one configuration on a set of scenes, and the paired comparison of two configurations.

An *incident scene* is a scene with an off-road exit or an at-fault collision. The report gives four numbers per
configuration: the incident scenes, the at-fault collisions among them, the mean scene score and the distance driven
per incident scene. A scene that scores zero without an incident left the corridor around the human path; these are
rare and are counted separately.

A paired comparison reads two configurations on the same scenes. Scenes of one recording session (see
``results.session_of``) are not independent, so the confidence interval of a mean score difference is a percentile
bootstrap that resamples whole recording sessions.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence

import numpy as np

from guardltf.evaluation.results import SceneResult, session_of

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 20261113
SCORE_TOLERANCE = 1e-3  # a score difference within this tolerance counts as unchanged


@dataclasses.dataclass(frozen=True)
class Summary:
    """The metrics of one configuration."""

    scenes: int
    incident_scenes: int
    at_fault_collisions: int
    off_road_exits: int
    corridor_exits: int
    mean_score: float
    distance_km: float

    @property
    def km_per_incident(self) -> float:
        """Distance driven per incident scene in km; infinite without an incident."""
        return self.distance_km / self.incident_scenes if self.incident_scenes else math.inf


def incident_scenes(results: Mapping[str, SceneResult], scene_ids: Sequence[str]) -> int:
    """Count the scenes with an off-road exit or an at-fault collision.

    Args:
        results: The scene results of the configuration.
        scene_ids: The scenes to count over.

    Returns:
        The number of incident scenes.
    """
    return sum(results[scene_id].incident for scene_id in scene_ids)


def at_fault_collisions(results: Mapping[str, SceneResult], scene_ids: Sequence[str]) -> int:
    """Count the scenes with an at-fault collision.

    Args:
        results: The scene results of the configuration.
        scene_ids: The scenes to count over.

    Returns:
        The number of scenes with an at-fault collision.
    """
    return sum(results[scene_id].at_fault_collision for scene_id in scene_ids)


def mean_score(results: Mapping[str, SceneResult], scene_ids: Sequence[str]) -> float:
    """Average the scene scores.

    Args:
        results: The scene results of the configuration.
        scene_ids: The scenes to average over; each must have a score.

    Returns:
        The mean scene score, or NaN for an empty list.
    """
    if not scene_ids:
        return math.nan
    return sum(results[scene_id].score for scene_id in scene_ids) / len(scene_ids)


def distance_km(results: Mapping[str, SceneResult], scene_ids: Sequence[str]) -> float:
    """Sum the distance driven.

    Args:
        results: The scene results of the configuration.
        scene_ids: The scenes to sum over.

    Returns:
        The distance in km.
    """
    return sum(results[scene_id].distance_m for scene_id in scene_ids) / 1000.0


def summarize(results: Mapping[str, SceneResult], scene_ids: Sequence[str]) -> Summary:
    """Compute the metrics of one configuration.

    Args:
        results: The scene results of the configuration.
        scene_ids: The scenes to evaluate, each with a valid result (see ``results.valid_scenes``).

    Returns:
        The metrics.

    Raises:
        ValueError: If a scene has no valid result.
    """
    invalid = [scene_id for scene_id in scene_ids if scene_id not in results or not results[scene_id].valid]
    if invalid:
        raise ValueError(f"{len(invalid)} scenes without a valid result, for example {invalid[0]}")
    return Summary(
        scenes=len(scene_ids),
        incident_scenes=incident_scenes(results, scene_ids),
        at_fault_collisions=at_fault_collisions(results, scene_ids),
        off_road_exits=sum(results[scene_id].off_road for scene_id in scene_ids),
        corridor_exits=sum(results[scene_id].corridor_exit for scene_id in scene_ids),
        mean_score=mean_score(results, scene_ids),
        distance_km=distance_km(results, scene_ids),
    )


def score_differences(
    baseline: Mapping[str, SceneResult], candidate: Mapping[str, SceneResult], scene_ids: Sequence[str]
) -> np.ndarray:
    """Compute the per-scene score differences, candidate minus baseline.

    Args:
        baseline: The scene results of the baseline configuration.
        candidate: The scene results of the candidate configuration.
        scene_ids: The scenes to compare; each must have a score in both configurations.

    Returns:
        One difference per scene, in the order of ``scene_ids``.
    """
    return np.array([candidate[scene_id].score - baseline[scene_id].score for scene_id in scene_ids], dtype=float)


def count_changes(differences: Sequence[float], tolerance: float = SCORE_TOLERANCE) -> tuple[int, int]:
    """Count the scenes whose score rises and falls.

    Args:
        differences: The per-scene score differences.
        tolerance: The smallest difference that counts as a change.

    Returns:
        The number of scenes with a higher score and the number with a lower score.
    """
    differences = np.asarray(differences, dtype=float)
    return int((differences > tolerance).sum()), int((differences < -tolerance).sum())


def session_bootstrap(
    differences: Sequence[float],
    sessions: Sequence[str],
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int | Sequence[int] = DEFAULT_SEED,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute a bootstrap interval of the mean difference, resampling recording sessions.

    Each resample draws as many sessions as there are, with replacement, and takes the ratio of the summed
    differences to the number of scenes in the drawn sessions.

    Args:
        differences: The per-scene score differences.
        sessions: The recording session of each scene.
        n_resamples: The number of bootstrap resamples.
        seed: The seed of the random generator, an integer or a sequence of integers.
        confidence: The coverage of the interval.

    Returns:
        The lower and upper percentile bounds of the mean difference; NaN without scenes.
    """
    differences = np.asarray(differences, dtype=float)
    if differences.size == 0:
        return (float("nan"), float("nan"))
    if len(sessions) != differences.size:
        raise ValueError("one session per difference is required")
    labels, index = np.unique(np.asarray(sessions), return_inverse=True)
    n_sessions = len(labels)
    session_sums = np.bincount(index, weights=differences, minlength=n_sessions)
    session_sizes = np.bincount(index, minlength=n_sessions).astype(float)
    generator = np.random.default_rng(seed)
    draws = generator.multinomial(n_sessions, np.full(n_sessions, 1.0 / n_sessions), size=n_resamples)
    means = (draws @ session_sums) / (draws @ session_sizes)
    tail = 50.0 * (1.0 - confidence)
    low, high = np.percentile(means, (tail, 100.0 - tail))
    return (float(low), float(high))


@dataclasses.dataclass(frozen=True)
class PairedComparison:
    """The paired comparison of a candidate with a baseline."""

    scenes: int
    sessions: int
    mean_difference: float  # mean scene score of the candidate minus that of the baseline
    interval: tuple[float, float]  # bootstrap interval of the mean difference over recording sessions
    scenes_up: int  # scenes in which the candidate scores higher
    scenes_down: int  # scenes in which the candidate scores lower


def compare(
    baseline: Mapping[str, SceneResult],
    candidate: Mapping[str, SceneResult],
    scene_ids: Sequence[str],
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int | Sequence[int] = DEFAULT_SEED,
) -> PairedComparison:
    """Compare two configurations on the same scenes.

    Args:
        baseline: The scene results of the baseline configuration.
        candidate: The scene results of the candidate configuration.
        scene_ids: The scenes to compare, each valid in both configurations (see ``results.valid_scenes``).
        n_resamples: The number of bootstrap resamples.
        seed: The seed of the bootstrap.

    Returns:
        The mean score difference with its interval and the counts of changed scenes.
    """
    differences = score_differences(baseline, candidate, scene_ids)
    sessions = [session_of(scene_id) for scene_id in scene_ids]
    scenes_up, scenes_down = count_changes(differences)
    return PairedComparison(
        scenes=len(scene_ids),
        sessions=len(set(sessions)),
        mean_difference=float(differences.sum() / len(differences)) if len(differences) else float("nan"),
        interval=session_bootstrap(differences, sessions, n_resamples=n_resamples, seed=seed),
        scenes_up=scenes_up,
        scenes_down=scenes_down,
    )
