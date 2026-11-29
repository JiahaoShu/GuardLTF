# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Print the metrics of closed-loop runs on a scene list, and the paired comparison with a baseline.

Usage:
    python -m guardltf.evaluation.report --runs RUN... [--baseline RUN...] --scenes splits/validation.txt

A run is a ``results-summary.json`` file or a run directory (see ``results.find_summaries``). Several runs of one
configuration are merged. Every configuration is read on the same scenes: the listed scenes with a valid result in
all of them.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence

from guardltf.evaluation import metrics
from guardltf.evaluation.results import SceneResult, load_runs, read_scene_list, session_of, valid_scenes

HEADER = (
    f"{'configuration':<24}{'scenes':>8}{'incident':>10}{'at-fault':>10}{'off-road':>10}{'corridor':>10}"
    f"{'mean score':>12}{'km/incident':>13}"
)


def format_row(name: str, summary: metrics.Summary) -> str:
    """Format the metrics of one configuration as a table row.

    Args:
        name: The name of the configuration.
        summary: Its metrics.

    Returns:
        The row, aligned with ``HEADER``.
    """
    return (
        f"{name:<24}{summary.scenes:>8}{summary.incident_scenes:>10}{summary.at_fault_collisions:>10}"
        f"{summary.off_road_exits:>10}{summary.corridor_exits:>10}{summary.mean_score:>12.4f}"
        f"{summary.km_per_incident:>13.2f}"
    )


def format_comparison(baseline_name: str, name: str, comparison: metrics.PairedComparison, n_resamples: int) -> str:
    """Format a paired comparison as one line.

    Args:
        baseline_name: The name of the baseline configuration.
        name: The name of the candidate configuration.
        comparison: The paired comparison.
        n_resamples: The number of bootstrap resamples behind the interval.

    Returns:
        The line.
    """
    low, high = comparison.interval
    return (
        f"paired {baseline_name} -> {name}: mean score {comparison.mean_difference:+.4f}, "
        f"95% interval [{low:+.4f}, {high:+.4f}] "
        f"(bootstrap over {comparison.sessions} recording sessions, {n_resamples} resamples); "
        f"score up in {comparison.scenes_up} scenes, down in {comparison.scenes_down}"
    )


def select_scenes(
    listed: Sequence[str], configurations: Mapping[str, Mapping[str, SceneResult]], allow_missing: bool
) -> list[str]:
    """Select the listed scenes that are valid in every configuration.

    Args:
        listed: The ids of the scene list.
        configurations: The scene results of each configuration by name.
        allow_missing: Evaluate on the common valid scenes even if some listed scenes are not among them.

    Returns:
        The sorted scene ids.

    Raises:
        SystemExit: If listed scenes have no valid result and ``allow_missing`` is False.
    """
    scene_ids = valid_scenes(listed, *configurations.values())
    for name, results in configurations.items():
        missing = sum(1 for scene_id in set(listed) if scene_id not in results or not results[scene_id].valid)
        if missing and not allow_missing:
            raise SystemExit(f"{name}: {missing} listed scenes have no valid result (use --allow-missing to skip them)")
    return scene_ids


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True, help="runs of the configuration to report")
    parser.add_argument("--baseline", nargs="+", default=[], help="runs of the configuration to compare with")
    parser.add_argument("--scenes", required=True, help="scene list, one scene id per line")
    parser.add_argument("--name", default="candidate", help="name of the configuration in the output")
    parser.add_argument("--baseline-name", default="baseline", help="name of the baseline in the output")
    parser.add_argument("--resamples", type=int, default=metrics.DEFAULT_RESAMPLES, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, nargs="+", default=[metrics.DEFAULT_SEED], help="bootstrap seed")
    parser.add_argument("--allow-missing", action="store_true", help="skip listed scenes without a valid result")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.baseline and args.name == args.baseline_name:
        parser.error("--name and --baseline-name must differ")
    listed = read_scene_list(args.scenes)
    configurations = {}
    if args.baseline:
        configurations[args.baseline_name] = load_runs(args.baseline)
    configurations[args.name] = load_runs(args.runs)
    scene_ids = select_scenes(listed, configurations, args.allow_missing)
    sessions = {session_of(scene_id) for scene_id in scene_ids}
    print(f"scenes: {len(scene_ids)} of {len(set(listed))} listed, from {len(sessions)} recording sessions")
    print(HEADER)
    for name, results in configurations.items():
        print(format_row(name, metrics.summarize(results, scene_ids)))
    if args.baseline:
        seed = args.seed[0] if len(args.seed) == 1 else args.seed
        comparison = metrics.compare(
            configurations[args.baseline_name], configurations[args.name], scene_ids, args.resamples, seed
        )
        print(format_comparison(args.baseline_name, args.name, comparison, args.resamples))


if __name__ == "__main__":
    main()
