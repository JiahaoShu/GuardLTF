# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Training of the near-field detector of the standstill module.

`labels` (reader of the simulator's rollout logs, gap ahead of the bumper, ordered targets), `dataset` (frames and
labels from stored rollouts, split by log file), `model` (network, checkpoints, export to the TorchScript module with
its meta file) and `train` (training, and evaluation on the test log files). See docs/training.md.
"""

from __future__ import annotations
