# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Evaluation of closed-loop AlpaSim runs (docs/evaluation.md).

``results`` reads the per-scene results of runs, ``metrics`` computes the metrics of a configuration and the paired
comparison of two, and ``report`` prints both (``python -m guardltf.evaluation.report``).
"""

from __future__ import annotations
