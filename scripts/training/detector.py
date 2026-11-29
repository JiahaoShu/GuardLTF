#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Training of the near-field detector, one command per step (see docs/training.md).

    detector.py build     stored rollouts -> data set                   (CPU; in parallel with --shard i/n)
    detector.py train     data set -> best.pt, last.pt, training log    (one GPU)
    detector.py evaluate  best.pt -> scores.npz, report.json, table     (--scores: the table again, no model)
    detector.py export    best.pt -> TorchScript module and meta file   (CPU)

A run directory holds `rollouts/<scene id>/<rollout id>/rollout.asl` at any depth; a repeated build skips the
finished parts. Training holds the training and validation images in memory (about 31 GB for the data set of the
report). The log lists `detector_<split>_logs.txt` are read from `--splits`, by default `splits/` of the repository.
"""

from __future__ import annotations

import argparse
import json
import sys

from guardltf.training.detector.dataset import SPLITS_DIR, build_dataset, split_files
from guardltf.training.detector.labels import find_rollouts
from guardltf.training.detector.model import ENCODER_WEIGHTS, export_detector
from guardltf.training.detector.train import evaluate, format_table, report_from_scores, train


def _build(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Run the builder; returns 1 when more than 2 % of the rollouts could not be read."""
    runs = list(args.runs)
    if args.runs_file:
        with open(args.runs_file) as fh:
            runs += [line.split()[0] for line in fh if line.strip() and not line.lstrip().startswith("#")]
    if not runs:
        parser.error("give --runs or --runs-file")
    index, count = (int(v) for v in args.shard.split("/"))
    if not 0 <= index < count:
        parser.error("--shard must be i/n with 0 <= i < n")
    import torch

    torch.set_num_threads(1)  # the resize is the only torch work; one thread per builder process
    rollouts = find_rollouts(runs)
    stats = build_dataset(rollouts, args.out, shard=(index, count), part_rollouts=args.part_rollouts)
    print(f"shard {index}/{count} of {len(rollouts)} rollouts: {stats}")
    return 1 if stats["errors"] > 0.02 * max(1, stats["rollouts"]) else 0


def _train(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    summary = train(args.data, split_files(args.splits), args.out, weights=args.weights, device=args.device)
    best = summary["best"]
    print(f"best validation loss {best['loss']:.4f} at epoch {best['epoch']} -> {args.out}/best.pt")
    return 0


def _evaluate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.scores:
        report = report_from_scores(args.scores)
    elif args.data and args.checkpoint and args.out:
        report = evaluate(args.data, args.checkpoint, split_files(args.splits), args.out, args.weights, args.device)
    else:
        parser.error("give --scores, or --data, --checkpoint and --out")
    print(format_table(report["table"]))
    print("validation thresholds:", json.dumps(report["validation_thresholds"]))
    return 0


def _export(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    meta = export_detector(args.checkpoint, args.out_dir, args.name, args.weights, args.data)
    print(f"wrote {args.out_dir}/{meta['ts_file']} (sha256 {meta['ts_sha256']}) and its meta file")
    print(f"checks: {meta['export']['parity']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one step."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("build", help="build the data set from stored closed-loop rollouts")
    sub.add_argument("--runs", nargs="+", default=[], help="run directories")
    sub.add_argument("--runs-file", help="file with one run directory per line")
    sub.add_argument("--out", required=True, help="data set directory")
    sub.add_argument("--shard", default="0/1", help="i/n: process the rollouts whose position modulo n is i")
    sub.add_argument("--part-rollouts", type=int, default=100, help="rollouts per part file")
    sub.set_defaults(step=_build)

    sub = commands.add_parser("train", help="train the detector with the hyperparameters of GuardLTF")
    sub.add_argument("--data", nargs="+", required=True, help="data set directories")
    sub.add_argument("--splits", default=SPLITS_DIR, help="directory with the detector_<split>_logs.txt files")
    sub.add_argument("--out", required=True, help="output directory")
    sub.add_argument("--weights", default=ENCODER_WEIGHTS, help="SegFormer checkpoint: Hugging Face id or directory")
    sub.add_argument("--device", default="auto")
    sub.set_defaults(step=_train)

    sub = commands.add_parser("evaluate", help="evaluate on the standstill frames of the test log files")
    sub.add_argument("--scores", help="scores.npz of an earlier evaluation: recompute the table only")
    sub.add_argument("--data", nargs="+", help="data set directories")
    sub.add_argument("--checkpoint", help="training checkpoint (best.pt)")
    sub.add_argument("--splits", default=SPLITS_DIR, help="directory with the detector_<split>_logs.txt files")
    sub.add_argument("--out", help="output directory")
    sub.add_argument("--weights", help="SegFormer checkpoint (default: the one recorded in the checkpoint)")
    sub.add_argument("--device", default="auto")
    sub.set_defaults(step=_evaluate)

    sub = commands.add_parser("export", help="export to the TorchScript module and the meta file the driver loads")
    sub.add_argument("--checkpoint", required=True, help="training checkpoint (best.pt)")
    sub.add_argument("--out-dir", required=True)
    sub.add_argument("--name", default="near_field_detector", help="base name of the two files")
    sub.add_argument("--weights", help="SegFormer checkpoint (default: the one recorded in the checkpoint)")
    sub.add_argument("--data", nargs="+", default=[], help="data set directories for the check on stored frames")
    sub.set_defaults(step=_export)

    args = parser.parse_args(argv)
    return args.step(args, commands.choices[args.command])


if __name__ == "__main__":
    sys.exit(main())
