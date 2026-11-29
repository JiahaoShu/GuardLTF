# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Tests of ``guardltf.evaluation`` on synthetic AlpaSim results, and checks of the scene lists in ``splits/``."""

from __future__ import annotations

import contextlib
import io
import json
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from guardltf.evaluation import metrics, report, results

SPLITS = Path(__file__).resolve().parents[1] / "splits"
SCENE_ID = re.compile(r"^\d{4}(\.\d{2}){5}_veh-\d+_\d{5}_\d{5}-[0-9a-f]{16}$")
SESSIONS = ("2021.05.25.14.24.08_veh-25", "2021.06.28.15.02.02_veh-38", "2021.09.16.19.27.01_veh-45")


def scene_id(session: int, index: int) -> str:
    """Return a scene id of the recording session ``SESSIONS[session]``, in the format of the scene packages."""
    return f"{SESSIONS[session]}_{100 * index:05d}_{100 * index + 60:05d}-{session:08x}{index:08x}"


def rollout(
    scene: str,
    score: float,
    off_road: bool = False,
    at_fault: bool = False,
    distance_m: float = 50.0,
    rejected: bool = False,
) -> dict[str, Any]:
    """Return one entry of the ``rollouts`` list of a results summary; a rejected scene has no metrics."""
    ids = {"clipgt_id": scene, "rollout_id": f"rollout-{scene[-16:]}"}
    if rejected:
        reason = "Waypoint 1 fails sanity check: route folds back on itself with angle 179.00 deg"
        return {**ids, "score": 0.0, "failure_reason": reason, "metrics": {**ids, "error": reason}}
    events = {"offroad": float(off_road), "collision_at_fault": float(at_fault), "dist_traveled_m": distance_m}
    events["offroad_or_collision_at_fault"] = float(off_road or at_fault)
    reason = "collision_at_fault" if at_fault else "offroad" if off_road else None
    return {**ids, "score": score, "failure_reason": reason, "metrics": {**ids, **events}}


def write_summary(path: Path, rollouts: Sequence[dict[str, Any]]) -> Path:
    """Write a results summary with the given entries of ``rollouts``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "rollouts": list(rollouts)}), encoding="utf-8")
    return path


def raises(exception: type[BaseException], function: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
    """Return True if calling ``function`` raises ``exception``."""
    try:
        function(*args, **kwargs)
    except exception:
        return True
    return False


def test_parse_rollout_reads_the_fields_and_the_validity() -> None:
    scene = scene_id(0, 1)
    result = results.parse_rollout(rollout(scene, 0.0, off_road=True, distance_m=12.5))
    assert result.scene_id == scene and result.rollout_id == f"rollout-{scene[-16:]}"
    assert result.valid and result.off_road and result.incident and not result.at_fault_collision
    assert result.score == 0.0 and result.distance_m == 12.5 and result.failure_reason == "offroad"
    assert not result.corridor_exit
    rejected = results.parse_rollout(rollout(scene, 0.0, rejected=True))
    assert not rejected.valid and not rejected.incident and not rejected.corridor_exit and rejected.distance_m == 0.0
    assert results.parse_rollout(rollout(scene, 0.0)).corridor_exit  # a zero without an incident
    assert not results.parse_rollout(rollout(scene, 0.4)).corridor_exit
    entry = rollout(scene, 0.0, at_fault=True)
    del entry["metrics"]["offroad_or_collision_at_fault"]
    assert results.parse_rollout(entry).incident  # read from the two event flags
    assert results.parse_rollout({"score": 1.0, "metrics": {"offroad": 0.0}}) is None  # no scene id


def test_runs_are_read_from_files_run_directories_and_parts(tmp_path: Path) -> None:
    single = write_summary(tmp_path / "run" / "aggregate" / "results-summary.json", [])
    part0 = write_summary(tmp_path / "parts" / "part0" / "aggregate" / "results-summary.json", [])
    part1 = write_summary(tmp_path / "parts" / "part1" / "aggregate" / "results-summary.json", [])
    assert results.find_summaries(single) == [single]
    assert results.find_summaries(tmp_path / "run") == [single]
    assert results.find_summaries(tmp_path / "parts") == [part0, part1]
    assert raises(FileNotFoundError, results.find_summaries, tmp_path / "empty")
    first = write_summary(tmp_path / "a.json", [rollout(scene_id(0, 1), 0.2), rollout(scene_id(0, 2), 1.0)])
    second = write_summary(tmp_path / "b.json", [rollout(scene_id(0, 1), 0.9), rollout(scene_id(1, 1), 0.5)])
    merged = results.load_runs([first, second])
    assert sorted(merged) == sorted([scene_id(0, 1), scene_id(0, 2), scene_id(1, 1)])
    assert merged[scene_id(0, 1)].score == 0.9  # a later run replaces an earlier one


def test_scene_lists_valid_scenes_and_scene_ids(tmp_path: Path) -> None:
    a, b, c = scene_id(0, 1), scene_id(0, 2), scene_id(1, 1)
    path = tmp_path / "scenes.txt"
    path.write_text(f"# header\n{a}\n\n{c}\n", encoding="utf-8")
    assert results.read_scene_list(path) == [a, c]
    first = {s: results.parse_rollout(rollout(s, 1.0)) for s in (a, b, c)}
    second = {a: results.parse_rollout(rollout(a, 1.0)), b: results.parse_rollout(rollout(b, 0.0, rejected=True))}
    assert results.valid_scenes([c, b, a], first) == sorted([a, b, c])
    assert results.valid_scenes([c, b, a], first, second) == [a]
    scene = "2021.05.25.14.24.08_veh-25_00934_01067-42c1346e9b585c5b"
    assert results.log_of(scene) == "2021.05.25.14.24.08_veh-25_00934_01067"
    assert results.session_of(scene) == "2021.05.25.14.24.08_veh-25"
    assert results.session_of(scene_id(1, 3)) == SESSIONS[1]
    assert raises(ValueError, results.session_of, "no_hash_part")
    assert raises(ValueError, results.session_of, "short-0123456789abcdef")


def test_metrics_of_a_small_synthetic_set() -> None:
    entries = [
        rollout(scene_id(0, 1), 1.0, distance_m=400.0),
        rollout(scene_id(0, 2), 0.5, distance_m=300.0),
        rollout(scene_id(1, 1), 0.0, off_road=True, distance_m=200.0),
        rollout(scene_id(1, 2), 0.0, at_fault=True, distance_m=100.0),
        rollout(scene_id(2, 1), 0.0, distance_m=500.0),  # corridor exit: a zero without an incident
        rollout(scene_id(2, 2), 0.0, rejected=True),
    ]
    by_scene = {entry["clipgt_id"]: results.parse_rollout(entry) for entry in entries}
    summary = metrics.summarize(by_scene, sorted(s for s, r in by_scene.items() if r.valid))
    assert summary.scenes == 5 and summary.incident_scenes == 2 and summary.corridor_exits == 1
    assert summary.at_fault_collisions == 1 and summary.off_road_exits == 1
    assert math.isclose(summary.mean_score, 1.5 / 5) and math.isclose(summary.distance_km, 1.5)
    assert math.isclose(summary.km_per_incident, 0.75)
    pair = [scene_id(0, 1), scene_id(1, 2)]
    assert metrics.incident_scenes(by_scene, pair) == 1 and metrics.at_fault_collisions(by_scene, pair) == 1
    assert math.isclose(metrics.mean_score(by_scene, pair), 0.5)
    assert math.isclose(metrics.distance_km(by_scene, pair), 0.5)
    assert math.isinf(metrics.summarize(by_scene, [scene_id(0, 1), scene_id(0, 2)]).km_per_incident)
    assert math.isnan(metrics.mean_score(by_scene, []))
    assert raises(ValueError, metrics.summarize, by_scene, [scene_id(0, 1), scene_id(2, 2)])  # a rejected scene
    assert raises(ValueError, metrics.summarize, by_scene, [scene_id(0, 9)])  # a scene without a result


def test_bootstrap_of_special_cases() -> None:
    low, high = metrics.session_bootstrap([0.1, 0.3, -0.1], ["a", "a", "a"], n_resamples=200)
    assert math.isclose(low, 0.1) and math.isclose(high, 0.1)  # one session: the mean
    low, high = metrics.session_bootstrap([0.2] * 6, ["a", "b", "b", "c", "c", "c"], n_resamples=500)
    assert math.isclose(low, 0.2) and math.isclose(high, 0.2)  # a constant difference
    assert all(math.isnan(bound) for bound in metrics.session_bootstrap([], []))
    assert raises(ValueError, metrics.session_bootstrap, [0.1, 0.2], ["a"])


def test_bootstrap_with_a_fixed_seed() -> None:
    sessions = [f"session-{k:02d}" for k in range(12) for _ in range(k + 1)]  # 78 scenes in 12 sessions
    differences = [0.3 * math.sin(index) for index in range(len(sessions))]
    first = metrics.session_bootstrap(differences, sessions, n_resamples=2000, seed=7)
    assert first == metrics.session_bootstrap(differences, sessions, n_resamples=2000, seed=7)
    assert first != metrics.session_bootstrap(differences, sessions, n_resamples=2000, seed=[7, 11])
    assert first[0] < float(np.mean(differences)) < first[1]
    narrow = metrics.session_bootstrap(differences, sessions, n_resamples=2000, seed=7, confidence=0.5)
    assert first[0] < narrow[0] < narrow[1] < first[1]
    order = list(range(len(sessions)))[::-1]
    reordered = metrics.session_bootstrap([differences[i] for i in order], [sessions[i] for i in order], seed=3)
    assert np.allclose(reordered, metrics.session_bootstrap(differences, sessions, seed=3), atol=1e-12)
    # The intervals of the report depend on this random stream.
    assert np.allclose(first, (-0.02275337134722018, 0.036193012391372535), atol=1e-12)
    default = metrics.session_bootstrap(differences, sessions)
    assert np.allclose(default, (-0.023289169573749453, 0.03810716872257759), atol=1e-12)


def test_paired_comparison() -> None:
    assert metrics.count_changes([0.5, 0.002, 0.0005, 0.0, -0.0005, -0.3]) == (2, 1)
    assert metrics.count_changes([0.0005, -0.0005], tolerance=0.0) == (1, 1)
    scenes = [scene_id(0, 1), scene_id(0, 2), scene_id(1, 1), scene_id(2, 1)]
    baseline = {s: results.parse_rollout(rollout(s, x)) for s, x in zip(scenes, (0.5, 1.0, 0.0, 0.8), strict=True)}
    candidate = {s: results.parse_rollout(rollout(s, x)) for s, x in zip(scenes, (1.0, 1.0, 0.4, 0.6), strict=True)}
    comparison = metrics.compare(baseline, candidate, scenes, n_resamples=500)
    assert comparison.scenes == 4 and comparison.sessions == 3
    assert math.isclose(comparison.mean_difference, (0.5 + 0.0 + 0.4 - 0.2) / 4)
    assert (comparison.scenes_up, comparison.scenes_down) == (2, 1)
    assert comparison.interval[0] <= comparison.mean_difference <= comparison.interval[1]


def _report(*arguments: object) -> list[str]:
    """Run ``python -m guardltf.evaluation.report`` with ``arguments`` and return the printed lines."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        report.main([str(argument) for argument in arguments])
    return output.getvalue().splitlines()


def test_report_command_line(tmp_path: Path) -> None:
    scenes = [scene_id(0, 1), scene_id(0, 2), scene_id(1, 1), scene_id(1, 2), scene_id(2, 1)]
    baseline = [
        rollout(scenes[0], 1.0, distance_m=400.0),
        rollout(scenes[1], 0.0, off_road=True, distance_m=100.0),
        rollout(scenes[2], 0.0, at_fault=True, distance_m=100.0),
        rollout(scenes[3], 0.5, distance_m=200.0),
        rollout(scenes[4], 0.0, distance_m=200.0),
    ]
    candidate = [
        rollout(scenes[0], 1.0, distance_m=400.0),
        rollout(scenes[1], 1.0, distance_m=300.0),
        rollout(scenes[2], 0.0, at_fault=True, distance_m=100.0),
        rollout(scenes[3], 0.25, distance_m=100.0),
        rollout(scenes[4], 0.0, distance_m=300.0),
    ]
    write_summary(tmp_path / "baseline" / "aggregate" / "results-summary.json", baseline)
    write_summary(tmp_path / "candidate" / "part0" / "aggregate" / "results-summary.json", candidate[:3])
    write_summary(tmp_path / "candidate" / "part1" / "aggregate" / "results-summary.json", candidate[3:])
    listed = tmp_path / "scenes.txt"
    listed.write_text("\n".join(scenes) + "\n", encoding="utf-8")
    runs = ("--runs", tmp_path / "candidate", "--scenes", listed)
    lines = _report(*runs, "--baseline", tmp_path / "baseline", "--resamples", 200)
    assert lines[0] == "scenes: 5 of 5 listed, from 3 recording sessions"
    assert lines[1] == report.HEADER
    # columns: scenes, incident scenes, at-fault collisions, off-road exits, corridor exits, mean score, km per incident
    assert lines[2].split() == ["baseline", "5", "2", "1", "1", "1", "0.3000", "0.50"]
    assert lines[3].split() == ["candidate", "5", "1", "1", "0", "1", "0.4500", "1.20"]
    assert lines[4].startswith("paired baseline -> candidate: mean score +0.1500, 95% interval [")
    assert lines[4].endswith("(bootstrap over 3 recording sessions, 200 resamples); score up in 1 scenes, down in 1")
    lines = _report(*runs, "--name", "GuardLTF")
    assert len(lines) == 3 and lines[2].split()[0] == "GuardLTF"  # no paired comparison
    listed.write_text("\n".join([*scenes, scene_id(2, 7)]) + "\n", encoding="utf-8")
    assert raises(SystemExit, _report, *runs)  # a listed scene without a result
    assert _report(*runs, "--allow-missing")[0] == "scenes: 5 of 6 listed, from 3 recording sessions"


def test_scene_lists_of_the_splits() -> None:
    validation = results.read_scene_list(SPLITS / "validation.txt")
    development = results.read_scene_list(SPLITS / "development.txt")
    assert len(validation) == 3625 and len(development) == 7521
    for scenes in (validation, development):
        assert scenes == sorted(set(scenes))
        assert all(SCENE_ID.match(scene) for scene in scenes)
    assert not set(validation) & set(development)
    validation_sessions = {results.session_of(scene) for scene in validation}
    development_sessions = {results.session_of(scene) for scene in development}
    assert len(validation_sessions) == 21 and len(development_sessions) == 44
    # The lists are disjoint by scene, not by session: 1,214 development scenes are from the validation sessions.
    assert sum(results.session_of(scene) in validation_sessions for scene in development) == 1214
    assert len(development_sessions - validation_sessions) == 23
    assert len({results.log_of(scene) for scene in validation} & {results.log_of(scene) for scene in development}) == 50
    rejected = [line.split("\t") for line in (SPLITS / "rejected.txt").read_text(encoding="utf-8").splitlines()]
    assert sum(part == "validation" for _, part in rejected) == 21
    assert sum(part == "development" for _, part in rejected) == 50
    assert not {scene for scene, _ in rejected} & (set(validation) | set(development))
