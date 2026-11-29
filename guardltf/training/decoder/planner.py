# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The Latent TransFuser planner as the training loop sees it, and the output of the frozen public decoder per row.

The backbone, the BEV head and the detection head stay frozen; only the planning decoder (``planning_decoder.*``) is
trained. The decoder is a flow model: from the backbone features it computes context tokens, integrates a velocity
field over a fixed number of Euler steps to a normalised end state, and decodes that state into two plan
representations:

* the *action plan*: predicted accelerations and curvatures rolled out with a unicycle model;
* the *path plan*: predicted waypoints placed on the predicted path.

The driver serves the action plan below ``SERVED_SWITCH_MPS`` and the path plan from that speed on.

The distillation terms compare the trained decoder with the public one. The public decoder's end state and its two
plans are computed once per row, in the numerical regime of the training forward (same autocast, same integration),
and stored next to the rows together with the margins of both plans on the row's label raster. The margins decide
which rows are hinge-active.

This module is written against py123d-garage v0.2.2 and uses private members of its ``FlowPlanningDecoder``; all
imports of that package are local to the functions.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from guardltf.training.decoder.boundary import PLAN_STEPS, RASTER_STEP_M, footprint_template, plan_margins_torch
from guardltf.training.decoder.data import RowStore, frame_rows_dataset, load_rollout_features, write_reference

if TYPE_CHECKING:
    import torch

DECODER_PREFIX = "planning_decoder."

Batch = tuple[np.ndarray, "torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]


def load_policy(checkpoint: str, sensor_rig: str, work_dir: str, device: str = "cuda") -> tuple[Any, Any]:
    """Build the planner exactly as the AlpaSim driver of py123d-garage builds it.

    Args:
        checkpoint: Checkpoint file of the planner; its ``config.yaml`` must lie next to it.
        sensor_rig: Sensor-rig file of the evaluation.
        work_dir: Directory for the files Hydra writes.
        device: Torch device.

    Returns:
        The policy in eval mode on the device, and the evaluation configuration it was built from.
    """
    import torch
    from py123d_garage.common.config_help import load_evaluation_config
    from py123d_garage.config.schema.evaluation.alpasim_config import AlpasimBenchmarkConfig
    from py123d_garage.evaluation.alpasim.help.config_help import build_policy

    overrides = [
        f"hydra.run.dir={work_dir}",
        f"policy_config.evaluation_checkpoint_files=[{checkpoint}]",
        f"policy_config.evaluation_sensor_rig_file={sensor_rig}",
    ]
    config = load_evaluation_config(AlpasimBenchmarkConfig, "evaluate_alpasim", overrides)
    return build_policy(config, torch.device(device)), config


def freeze_all_but_decoder(policy: Any) -> list[str]:
    """Freeze every weight except the planning decoder's and keep the whole policy in eval mode.

    Eval mode keeps the batch-norm statistics of the frozen parts fixed and switches dropout off.

    Args:
        policy: The planner.

    Returns:
        Sorted names of the trainable parameters.
    """
    import torch

    flow = policy.policy_config.planning_config.flow_config
    if float(flow.noise_temperature) != 0.0 or int(flow.num_averaged_samples) != 1:
        raise ValueError("the decoder must be deterministic: noise temperature 0 and one averaged sample")
    norms = [m for m in policy.planning_decoder.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if norms:
        raise ValueError("the planning decoder contains batch-norm layers; eval-mode training would not update them")
    policy.eval()
    names = sorted(n for n, _ in policy.named_parameters() if n.startswith(DECODER_PREFIX))
    trainable = set(names)
    for name, param in policy.named_parameters():
        param.requires_grad_(name in trainable)
    return names


def backbone_features(policy: Any, camera: torch.Tensor, mixed_precision: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Features of the frozen backbone.

    Args:
        policy: The planner.
        camera: Camera canvases of a batch as cached by py123d-garage (uint8).
        mixed_precision: Run the backbone under bfloat16 autocast.

    Returns:
        BEV features and fusion registers, the two inputs of the planning decoder.
    """
    import torch

    with torch.no_grad(), torch.autocast(camera.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        bev, _image, registers = policy.backbone(camera.float(), None)
    return bev, registers


def integrate_flow(decoder: Any, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Euler integration of the decoder's velocity field, with gradients.

    The public decoder integrates under ``no_grad``; this is the same computation with the graph kept. The state
    starts at zero (noise temperature 0) and stays float32 under autocast.

    Args:
        decoder: The planning decoder.
        tokens: Its context tokens.

    Returns:
        The normalised end state (B, 1, S) and the speed (B,) that the decoder read from its input.
    """
    import torch
    from py123d_garage.policy.transfuser.network.decoder import flow_planning_decoder

    flow = decoder._config.planning_config.flow_config
    context, speed = flow_planning_decoder._split_speed(tokens)
    batch = context.shape[0]
    state = torch.zeros((batch, 1, decoder._num_state_values), device=context.device, dtype=torch.float32)
    for step in range(flow.num_inference_steps):
        time = torch.full((batch,), step / flow.num_inference_steps, device=state.device, dtype=state.dtype)
        state = state + decoder._velocity(context, state, time) / flow.num_inference_steps
    return state, speed


def plan_representations(decoder: Any, state: torch.Tensor, speed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode a flow end state into the two plan representations, with gradients.

    Args:
        decoder: The planning decoder.
        state: Normalised end state (B, 1, S).
        speed: Ego speed (B,) as returned by ``integrate_flow``.

    Returns:
        The action plan and the path plan, each (B, 64, 3) rear-axle poses in the ego frame of the replan.
    """
    from py123d_garage.policy.transfuser.network.decoder import flow_planning_decoder
    from py123d_garage.policy.transfuser.network.decoder.unicycle import rollout, state_to_actions

    waypoints_n, actions_n, path_n = decoder._unpack(state)
    waypoints = waypoints_n * decoder.pose_scale + decoder.pose_mean
    path = path_n * decoder.path_scale + decoder.path_mean
    actions = state_to_actions(actions_n, speed, decoder._action_config)
    plan_actions = rollout(actions, speed, decoder._action_config)
    plan_on_path = flow_planning_decoder.place_on_path(waypoints, path)
    return plan_actions, plan_on_path


def decode(
    policy: Any,
    bev: torch.Tensor,
    registers: torch.Tensor,
    speed: torch.Tensor,
    target_points: torch.Tensor,
    mixed_precision: bool,
) -> dict[str, torch.Tensor]:
    """Forward pass of the planning decoder on backbone features, with gradients.

    Args:
        policy: The planner.
        bev: BEV features of the backbone, float32.
        registers: Fusion registers of the backbone, float32.
        speed: Ego speed (B, 1) in m/s.
        target_points: Route target points of the batch.
        mixed_precision: Run the decoder under bfloat16 autocast.

    Returns:
        ``end_state`` (B, 1, S), ``plan_actions`` and ``plan_on_path`` (B, 64, 3).
    """
    import torch

    decoder = policy.planning_decoder
    with torch.enable_grad(), torch.autocast(bev.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        # With gradients enabled the decoder returns its context tokens instead of a sampled plan.
        tokens = decoder(bev, target_points, speed, None, None, None, fusion_registers=registers)
        state, decoder_speed = integrate_flow(decoder, tokens)
        plan_actions, plan_on_path = plan_representations(decoder, state, decoder_speed)
    return {"end_state": state, "plan_actions": plan_actions, "plan_on_path": plan_on_path}


def decode_reference(
    policy: Any,
    bev: torch.Tensor,
    registers: torch.Tensor,
    speed: torch.Tensor,
    target_points: torch.Tensor,
    mixed_precision: bool,
) -> dict[str, torch.Tensor]:
    """Output of the decoder without a training step, in the numerical regime of the training forward.

    Args:
        policy: The planner with the public weights.
        bev: BEV features of the backbone, float32.
        registers: Fusion registers of the backbone, float32.
        speed: Ego speed (B, 1) in m/s.
        target_points: Route target points of the batch.
        mixed_precision: Run the decoder under bfloat16 autocast.

    Returns:
        Detached float32 tensors ``end_state`` (B, S), ``plan_actions`` and ``plan_on_path`` (B, 64, 3).
    """
    out = decode(policy, bev, registers, speed, target_points, mixed_precision)
    policy.zero_grad(set_to_none=True)
    state = out["end_state"].detach().float()
    return {
        "end_state": state.reshape(state.shape[0], -1),
        "plan_actions": out["plan_actions"].detach().float(),
        "plan_on_path": out["plan_on_path"].detach().float(),
    }


def margins_on_rasters(plans: torch.Tensor, rasters: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Margins of plans on stored rasters, computed on the device of the plans.

    Args:
        plans: Plans (N, 64, 3).
        rasters: Stored int8 rasters (N, height, width).
        chunk: Rows per evaluation block.

    Returns:
        float32 margins (N, 64) with the hard minimum over the footprint samples; NaN where undefined.
    """
    import torch

    device = plans.device
    template = torch.tensor(footprint_template(), dtype=torch.float32, device=device)
    out = []
    for s in range(0, len(plans), chunk):
        grid = torch.as_tensor(np.asarray(rasters[s : s + chunk]), device=device).float() * RASTER_STEP_M
        margin, valid = plan_margins_torch(plans[s : s + chunk].float(), grid, template, 0.0, PLAN_STEPS)
        out.append(torch.where(valid, margin, torch.full_like(margin, float("nan"))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, PLAN_STEPS), np.float32)


def _frame_batches(
    policy: Any, cache: Any, store: RowStore, rows: np.ndarray, batch_size: int, workers: int, mixed_precision: bool
) -> Iterator[Batch]:
    """Decoder inputs of frame rows: the frozen backbone runs on the cached camera canvases."""
    import torch

    device = next(policy.parameters()).device
    dataset = frame_rows_dataset(cache, store.fields["dataset_index"][rows], store.key[rows])
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    for batch in loader:
        bev, registers = backbone_features(policy, batch["camera"].to(device), mixed_precision)
        speed = batch["speed"].to(device).float().reshape(-1, 1)
        yield np.asarray(batch["row"], np.int64), bev, registers, speed, batch["target_points"].to(device).float()


def _rollout_batches(
    policy: Any, features_dir: str, store: RowStore, rows: np.ndarray, batch_size: int
) -> Iterator[Batch]:
    """Decoder inputs of rollout rows: the backbone features recorded at the replans."""
    device = next(policy.parameters()).device
    features = load_rollout_features(features_dir, store.key[rows])
    for s in range(0, len(rows), batch_size):
        part = slice(s, s + batch_size)
        bev, registers, speed, target_points = (
            features[name][part].to(device) for name in ("bev", "registers", "speed", "target_points")
        )
        yield np.arange(s, min(s + batch_size, len(rows))), bev, registers, speed, target_points


def _shard_reference(
    policy: Any, batches: Iterator[Batch], rasters_of: Any, count: int, mixed_precision: bool
) -> dict[str, np.ndarray]:
    """Reference output of the rows of one shard."""
    out: dict[str, np.ndarray] = {
        "plan_actions": np.zeros((count, PLAN_STEPS, 3), np.float32),
        "plan_on_path": np.zeros((count, PLAN_STEPS, 3), np.float32),
        "margin_actions": np.zeros((count, PLAN_STEPS), np.float32),
        "margin_on_path": np.zeros((count, PLAN_STEPS), np.float32),
    }
    done = np.zeros(count, bool)
    for local, bev, registers, speed, target_points in batches:
        ref = decode_reference(policy, bev.float(), registers.float(), speed, target_points, mixed_precision)
        if "end_state" not in out:
            out["end_state"] = np.zeros((count, ref["end_state"].shape[1]), np.float32)
        rasters = rasters_of(local)
        out["end_state"][local] = ref["end_state"].cpu().numpy()
        for name in ("actions", "on_path"):
            out[f"plan_{name}"][local] = ref[f"plan_{name}"].cpu().numpy()
            out[f"margin_{name}"][local] = margins_on_rasters(ref[f"plan_{name}"], rasters)
        done[local] = True
    if not done.all():
        raise RuntimeError(f"{int((~done).sum())} of {count} rows got no reference output")
    plans_finite = np.isfinite(out["plan_actions"]).all((1, 2)) & np.isfinite(out["plan_on_path"]).all((1, 2))
    out["finite"] = np.isfinite(out["end_state"]).all(1) & plans_finite
    return out


def build_reference(
    directory: str,
    policy: Any,
    mixed_precision: bool,
    cache: Any = None,
    features_dir: str | None = None,
    batch_size: int = 64,
    workers: int = 12,
) -> None:
    """Compute and store the public decoder's output for all rows of a directory.

    Args:
        directory: Row directory; one ``reference_NNN.npz`` is written per row shard.
        policy: The planner with the public weights, prepared by ``freeze_all_but_decoder``.
        mixed_precision: bfloat16 autocast, as in training.
        cache: Frame cache for frame rows; leave None for rollout rows.
        features_dir: Feature directory for rollout rows; leave None for frame rows.
        batch_size: Rows per forward pass.
        workers: Loader processes for frame rows.
    """
    if (cache is None) == (features_dir is None):
        raise ValueError("give the frame cache for frame rows or the feature directory for rollout rows")
    store = RowStore(directory)
    for shard in range(len(store.paths)):
        rows = np.nonzero(store.shard_of == shard)[0]
        if cache is not None:
            batches = _frame_batches(policy, cache, store, rows, batch_size, workers, mixed_precision)
        else:
            batches = _rollout_batches(policy, str(features_dir), store, rows, batch_size)
        rasters_of = lambda local, r=rows: store.rasters(r[local])  # noqa: E731
        fields = _shard_reference(policy, batches, rasters_of, len(rows), mixed_precision)
        write_reference(store.paths[shard], store.key[rows], fields)
        bad = int((~fields["finite"]).sum())
        print(f"reference output: shard {shard}, {len(rows)} rows, {bad} not finite", flush=True)
