# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Training of the road-boundary-aware decoder of GuardLTF.

Modules, in the order of the pipeline (see ``docs/training.md``):

* ``boundary``    signed distance to the drivable-area boundary and the margin of the vehicle footprint
* ``road_users``  boxes of the other road users along a plan, and the failure of a rollout
* ``data``        planner inputs of the rows (cached frames, replayed rollouts), their storage and the batches
* ``labels``      building the training rows for frames and for rollout replans
* ``planner``     the planner as the training loop sees it, and the output of the frozen public decoder per row
* ``losses``      distillation terms, boundary hinge, road-user hinge
* ``train``       settings of the three runs, the training loop, the export with weight interpolation
"""

from __future__ import annotations
