#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Training of the road-boundary-aware decoder, one command per step (see docs/training.md).

    decoder.py index-frames     frame cache -> frame index                      (py123d-garage environment)
    decoder.py label-frames     frame index -> frame rows                       (AlpaSim environment)
    decoder.py record-rollouts  AlpaSim runs -> recorded planner inputs         (py123d-garage driver, GPU)
    decoder.py label-rollouts   AlpaSim runs + recorded inputs -> rollout rows  (AlpaSim environment)
    decoder.py reference        rows -> output of the public decoder per row    (py123d-garage, GPU)
    decoder.py train            rows -> decoder weights at checkpoint steps     (py123d-garage, one GPU)
    decoder.py export           weights -> checkpoint in the public layout      (torch, CPU)

`--run` selects the training run: final (the decoder of GuardLTF), intermediate (the decoder that drives the second
rollout iteration) or preliminary (the decoder of the ablation, frames only). The export takes the step and the
interpolation factor of the run: final and intermediate take the weights after 2,000 steps with factor 0.75;
preliminary takes the weights after 4,000 steps as they are.
"""

from __future__ import annotations

import argparse
import os

from guardltf.training.decoder import data, labels, planner
from guardltf.training.decoder.train import CONFIGS, OptimConfig, by_name, export_decoder, train


def _read_list(path: str | None) -> list[str]:
    """Non-empty lines of a text file; an empty list without a file."""
    if not path:
        return []
    with open(path) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def _index_frames(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    _, config = planner.load_policy(args.checkpoint, args.sensor_rig, os.path.join(args.work_dir, "hydra"), "cpu")
    cache_dir = os.path.join(args.work_dir, "cache")
    cache = data.open_frame_cache(config.policy_config, args.cache_store, cache_dir, args.workers)
    labels.index_frames(cache, args.out, args.workers, _read_list(args.forbidden_logs))


def _label_frames(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    labels.build_frame_rows(args.index, args.out, labels.DrivableArea(args.map_cache, args.map_env), args.workers)


def _record_rollouts(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    data.record_features(args.runs, args.out, args.checkpoint, args.sensor_rig, _read_list(args.scenes) or None)


def _label_rollouts(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    labels.build_rollout_rows(args.runs, args.features, args.out, args.workers)


def _reference(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    policy, config = planner.load_policy(args.checkpoint, args.sensor_rig, os.path.join(args.work_dir, "hydra"))
    planner.freeze_all_but_decoder(policy)
    mixed = OptimConfig().mixed_precision and next(policy.parameters()).device.type == "cuda"
    if args.features:
        planner.build_reference(args.rows, policy, mixed, features_dir=args.features)
    else:
        cache_dir = os.path.join(args.work_dir, "cache")
        cache = data.open_frame_cache(config.policy_config, args.cache_store, cache_dir, args.workers)
        planner.build_reference(args.rows, policy, mixed, cache=cache, workers=args.workers)


def _train(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    cfg = by_name(args.run)
    if cfg.uses_rollouts and not (args.rollouts and args.features):
        parser.error(f"--run {args.run} needs --rollouts and --features")
    withheld = None
    if args.withheld_scenes:
        with open(args.withheld_scenes) as f:
            withheld = [line.strip() for line in f if line.strip()]
    policy, config = planner.load_policy(args.checkpoint, args.sensor_rig, os.path.join(args.out, "hydra"))
    cache_dir = os.path.join(args.out, "cache")
    cache = data.open_frame_cache(config.policy_config, args.cache_store, cache_dir, args.workers)
    train(policy, cache, args.frames, args.out, cfg, args.rollouts, args.features, withheld, args.workers)


def _export(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    settings = by_name(args.run).export
    weights = os.path.join(args.weights_dir, f"decoder_step_{settings.step}.pt")
    print(export_decoder(args.public, weights, settings.factor, args.out))


def _planner_args(sub: argparse.ArgumentParser) -> None:
    """Arguments of the commands that load the planner."""
    sub.add_argument("--checkpoint", required=True, help="checkpoint of the public LTF planner")
    sub.add_argument("--sensor-rig", required=True, help="sensor-rig file next to the checkpoint")
    sub.add_argument("--work-dir", required=True, help="directory for temporary files")


def main(argv: list[str] | None = None) -> None:
    """Run one step."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("index-frames", help="frame cache -> frame index")
    _planner_args(sub)
    sub.add_argument("--cache-store", required=True, help="name of the frame cache store")
    sub.add_argument("--out", required=True, help="frame index (.npz)")
    sub.add_argument("--forbidden-logs", help="file with log names that must not occur in training")
    sub.add_argument("--workers", type=int, default=12)
    sub.set_defaults(step=_index_frames)

    sub = commands.add_parser("label-frames", help="frame index -> frame rows")
    sub.add_argument("--index", required=True, help="frame index (.npz)")
    sub.add_argument("--out", required=True, help="directory of the frame rows")
    sub.add_argument("--map-cache", required=True, help="root of the trajdata map cache of AlpaSim")
    sub.add_argument("--map-env", default="nuplan_test")
    sub.add_argument("--workers", type=int, default=12)
    sub.set_defaults(step=_label_frames)

    sub = commands.add_parser("record-rollouts", help="AlpaSim runs -> recorded planner inputs")
    sub.add_argument("--runs", nargs="+", required=True, help="AlpaSim run directories")
    sub.add_argument("--out", required=True, help="feature directory")
    sub.add_argument("--checkpoint", required=True)
    sub.add_argument("--sensor-rig", required=True)
    sub.add_argument("--scenes", help="file with the scene ids to keep")
    sub.set_defaults(step=_record_rollouts)

    sub = commands.add_parser("label-rollouts", help="AlpaSim runs + recorded inputs -> rollout rows")
    sub.add_argument("--runs", nargs="+", required=True, help="AlpaSim run directories")
    sub.add_argument("--features", required=True, help="feature directory of record-rollouts")
    sub.add_argument("--out", required=True, help="directory of the rollout rows")
    sub.add_argument("--workers", type=int, default=12)
    sub.set_defaults(step=_label_rollouts)

    sub = commands.add_parser("reference", help="rows -> output of the public decoder per row")
    _planner_args(sub)
    sub.add_argument("--rows", required=True, help="row directory")
    source = sub.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache-store", help="frame cache store (frame rows)")
    source.add_argument("--features", help="feature directory (rollout rows)")
    sub.add_argument("--workers", type=int, default=12)
    sub.set_defaults(step=_reference)

    sub = commands.add_parser("train", help="rows -> decoder weights at checkpoint steps")
    sub.add_argument("--run", required=True, choices=sorted(CONFIGS))
    sub.add_argument("--checkpoint", required=True, help="checkpoint of the public LTF planner")
    sub.add_argument("--sensor-rig", required=True, help="sensor-rig file next to the checkpoint")
    sub.add_argument("--cache-store", required=True, help="name of the frame cache store")
    sub.add_argument("--frames", required=True, help="directory of the frame rows")
    sub.add_argument("--out", required=True, help="output directory")
    sub.add_argument("--rollouts", help="directory of the rollout rows")
    sub.add_argument("--features", help="feature directory of the rollouts")
    sub.add_argument("--withheld-scenes", help="file with the rollout scenes that are never trained")
    sub.add_argument("--workers", type=int, default=12)
    sub.set_defaults(step=_train)

    sub = commands.add_parser("export", help="weights -> checkpoint in the public layout")
    sub.add_argument("--run", required=True, choices=sorted(CONFIGS))
    sub.add_argument("--public", required=True, help="checkpoint of the public LTF planner")
    sub.add_argument("--weights-dir", required=True, help="output directory of the train command")
    sub.add_argument("--out", required=True, help="checkpoint file to write")
    sub.set_defaults(step=_export)

    args = parser.parse_args(argv)
    args.step(args, commands.choices[args.command])


if __name__ == "__main__":
    main()
