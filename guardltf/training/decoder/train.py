# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Settings of the three training runs, the fine-tuning of the planning decoder and the export of its weights.

``final()`` returns the settings of the final decoder, the decoder of GuardLTF; ``preliminary()`` those of the
preliminary decoder of the ablation; ``intermediate()`` those of the decoder that drives the second iteration of the
rollout collection. Symbols in the comments are those of the loss equation of the report (Eq. 1).

Every weight of the planner is frozen except the planning decoder's. A batch holds recorded frames (drawn uniformly,
plus a share drawn from the hinge-active frames) and, for the intermediate and the final decoder, replans of
closed-loop rollouts (a share of them shortly before a failure). The frozen backbone runs on the frames; the rollout
rows bring their recorded backbone features. AdamW with a linear warm-up and a cosine decay; the decoder weights are
saved at the checkpoint steps.

The exported weights are ``public + factor * (trained - public)`` for every parameter of the planning decoder. With
factor 1 the trained weights are taken as they are. The output is a copy of the public checkpoint file in which only
these parameters are replaced, so it loads wherever the public checkpoint loads; the driver of GuardLTF reads the
planning decoder from it.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from guardltf.training.decoder.boundary import footprint_template
from guardltf.training.decoder.data import (
    FrameBatchSampler,
    RowStore,
    choose_withheld_scenes,
    draw_rollout_rows,
    frame_rows_dataset,
    hinge_active,
    hinge_allowed,
    load_rollout_features,
)
from guardltf.training.decoder.losses import decoder_loss
from guardltf.training.decoder.planner import DECODER_PREFIX, backbone_features, decode, freeze_all_but_decoder
from guardltf.training.decoder.road_users import HINGE_OFF_BITS

if TYPE_CHECKING:
    import torch

# The run that produced the published decoders drew one batch before step 0 for a check that is not part of this
# code. The same draw is discarded here, so that a run with the same seed sees the same rows at every step.
DISCARDED_DRAWS = 1
ROLLOUT_SEED_OFFSET = 5  # the rollout rows are drawn from their own generator, seeded with seed + offset


@dataclasses.dataclass(frozen=True)
class LossConfig:
    """Weights and margins of the loss.

    Args:
        end_state_weight: Weight of the end-state distillation term (lambda_s).
        arc_length_weight: Weight of the arc-length distillation term (lambda_l).
        boundary_weight: Weight of the hinge on the drivable-area boundary (lambda_h).
        boundary_margin_m: Margin m of that hinge.
        road_user_weight: Weight of the hinge on other road users; 0 switches the term off.
        road_user_margin_m: Margin m_a of that hinge.
        other_plan_weight: Weight of both hinges on the plan representation that is not served at the row's speed.
        active_end_state_weight: Row weight of the end-state term on hinge-active rows (1 on all other rows).
        boundary_softmin_m: Temperature of the soft minimum over the footprint samples, boundary hinge.
        road_user_softmin_m: The same for the road-user hinge.
    """

    end_state_weight: float = 90.0
    arc_length_weight: float = 18.0
    boundary_weight: float = 100.0
    boundary_margin_m: float = 0.15
    road_user_weight: float = 0.0
    road_user_margin_m: float = 0.5
    other_plan_weight: float = 0.5
    active_end_state_weight: float = 0.25
    boundary_softmin_m: float = 0.02
    road_user_softmin_m: float = 0.05


@dataclasses.dataclass(frozen=True)
class BatchConfig:
    """Rows of one training batch.

    Args:
        random_frames: Recorded frames drawn uniformly from all usable frames.
        active_frames: Recorded frames drawn uniformly from the hinge-active frames.
        rollout_rows: Replans of closed-loop rollouts appended to the batch.
        near_failure_rows: How many of the rollout rows are drawn from replans shortly before a failure.
    """

    random_frames: int = 48
    active_frames: int = 16
    rollout_rows: int = 0
    near_failure_rows: int = 0

    @property
    def size(self) -> int:
        """Rows per batch."""
        return self.random_frames + self.active_frames + self.rollout_rows


@dataclasses.dataclass(frozen=True)
class OptimConfig:
    """Optimiser and schedule.

    Args:
        steps: AdamW steps.
        learning_rate: Peak learning rate.
        warmup_steps: Steps of the linear warm-up; a cosine decay to zero follows.
        weight_decay: AdamW weight decay.
        clip_norm: Largest gradient norm.
        mixed_precision: bfloat16 autocast of the backbone and of the decoder (the flow state stays float32).
        seed: Seed of the batch sampler and of torch.
        checkpoint_steps: Steps after which the decoder weights are saved.
        log_every: Steps between two lines of the training log.
    """

    steps: int = 4000
    learning_rate: float = 1e-5
    warmup_steps: int = 200
    weight_decay: float = 0.0
    clip_norm: float = 1.0
    mixed_precision: bool = True
    seed: int = 20261105
    checkpoint_steps: tuple[int, ...] = (2000, 3000, 4000)
    log_every: int = 50


@dataclasses.dataclass(frozen=True)
class ExportConfig:
    """Which weights become the decoder file.

    Args:
        step: Training step of the saved weights.
        factor: Interpolation factor; the exported weights are ``factor * trained + (1 - factor) * public``.
    """

    step: int = 4000
    factor: float = 1.0


@dataclasses.dataclass(frozen=True)
class DecoderTrainingConfig:
    """All settings of one training run.

    Args:
        loss: Loss weights and margins.
        batch: Batch composition.
        optim: Optimiser and schedule.
        export: Step and interpolation factor of the exported decoder.
        withheld_fraction: Share of the rollout scenes with a failure whose rows are never trained.
    """

    loss: LossConfig = LossConfig()
    batch: BatchConfig = BatchConfig()
    optim: OptimConfig = OptimConfig()
    export: ExportConfig = ExportConfig()
    withheld_fraction: float = 0.0

    @property
    def uses_rollouts(self) -> bool:
        """True when the batches contain rollout rows."""
        return self.batch.rollout_rows > 0


def preliminary() -> DecoderTrainingConfig:
    """Settings of the preliminary decoder: recorded frames, distillation and the boundary hinge.

    Returns:
        The configuration of the preliminary decoder (weights after 4,000 steps, not interpolated).
    """
    return DecoderTrainingConfig()


def final() -> DecoderTrainingConfig:
    """Settings of the final decoder: recorded frames plus closed-loop rollouts, both hinges.

    Returns:
        The configuration of the decoder of GuardLTF (weights after 2,000 steps, interpolated with factor 0.75).
    """
    return DecoderTrainingConfig(
        loss=LossConfig(boundary_weight=30.0, road_user_weight=30.0),
        batch=BatchConfig(random_frames=24, active_frames=8, rollout_rows=32, near_failure_rows=16),
        export=ExportConfig(step=2000, factor=0.75),
        withheld_fraction=0.2,
    )


def intermediate() -> DecoderTrainingConfig:
    """Settings of the intermediate decoder that drove the second iteration of the rollout collection.

    It is trained like the final decoder, on the rollouts of the first iteration only and without the road-user hinge.

    Returns:
        The configuration of the intermediate decoder (weights after 2,000 steps, interpolated with factor 0.75).
    """
    return dataclasses.replace(final(), loss=LossConfig(boundary_weight=30.0))


CONFIGS = {"preliminary": preliminary, "intermediate": intermediate, "final": final}


def by_name(name: str) -> DecoderTrainingConfig:
    """Settings of a training run by name.

    Args:
        name: ``preliminary``, ``intermediate`` or ``final``.

    Returns:
        The configuration of that run.
    """
    if name not in CONFIGS:
        raise ValueError(f"unknown training run {name!r}: one of {sorted(CONFIGS)}")
    return CONFIGS[name]()


def learning_rate(step: int, total: int, peak: float, warmup: int) -> float:
    """Learning rate of a step: linear warm-up, then a cosine decay to zero.

    Args:
        step: Step number, starting at 0.
        total: Number of steps.
        peak: Learning rate at the end of the warm-up.
        warmup: Number of warm-up steps.

    Returns:
        The learning rate of the step.
    """
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@dataclasses.dataclass
class RowFlags:
    """Rows of one kind with the flags the sampler and the loss need.

    Args:
        store: The rows.
        allowed: Boolean (N,), rows on which the boundary hinge may act.
        active: Boolean (N,), usable hinge-active rows.
        usable: Row numbers that may be drawn.
        near: Row numbers of usable replans shortly before a failure (rollout rows only).
        features: Recorded planner inputs of the usable rows (rollout rows only).
        position: Position of every row in ``features``, -1 for rows that are not usable (rollout rows only).
    """

    store: RowStore
    allowed: np.ndarray
    active: np.ndarray
    usable: np.ndarray
    near: np.ndarray | None = None
    features: Mapping[str, Any] | None = None
    position: np.ndarray | None = None


def prepare_frames(store: RowStore, margin_m: float) -> RowFlags:
    """Flags of the frame rows.

    Args:
        store: Frame rows with reference output.
        margin_m: Margin m of the boundary hinge.

    Returns:
        The rows with their flags.
    """
    speed, human = store.fields["speed"], store.fields["human_margin"]
    usable = store.usable()
    active = hinge_active(store.served_margin(), speed, human, margin_m) & usable
    if not active.any():
        raise ValueError("no hinge-active frame")
    return RowFlags(store, hinge_allowed(speed, human), active, np.nonzero(usable)[0])


def prepare_rollouts(store: RowStore, features_dir: str, margin_m: float, withheld: Sequence[str]) -> RowFlags:
    """Flags and recorded planner inputs of the rollout rows.

    Args:
        store: Rollout rows with reference output.
        features_dir: Directory of the recorded backbone features.
        margin_m: Margin m of the boundary hinge.
        withheld: Scenes whose rows are never trained.

    Returns:
        The rows with their flags and features.
    """
    speed, human = store.fields["speed"], store.fields["human_margin"]
    usable = store.usable() & ~np.isin(store.fields["scene"].astype(str), list(withheld))
    rows = np.nonzero(usable)[0]
    if not len(rows):
        raise ValueError("no usable rollout row")
    position = np.full(store.n, -1, np.int64)
    position[rows] = np.arange(len(rows))
    return RowFlags(
        store,
        hinge_allowed(speed, human) & usable,
        hinge_active(store.served_margin(), speed, human, margin_m) & usable,
        rows,
        near=np.nonzero(np.asarray(store.fields["near_failure"], bool) & usable)[0],
        features=load_rollout_features(features_dir, store.key[rows]),
        position=position,
    )


def _targets(flags: RowFlags, rows: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    """Labels and reference output of rows as tensors on the device."""
    import torch

    reference = flags.store.reference
    assert reference is not None
    out = {}
    for name in ("end_state", "plan_actions", "plan_on_path"):
        out[name] = torch.as_tensor(np.asarray(reference[name])[rows], device=device).float()
    out["raster"] = torch.as_tensor(flags.store.rasters(rows), device=device)
    out["speed"] = torch.as_tensor(np.asarray(flags.store.fields["speed"])[rows], device=device).float()
    out["allowed"] = torch.as_tensor(flags.allowed[rows], device=device)
    out["active"] = torch.as_tensor(flags.active[rows], device=device)
    return out


def _rollout_part(
    flags: RowFlags, rows: np.ndarray, bev: torch.Tensor, registers: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Recorded planner inputs of rollout rows, cast to the precision of the backbone outputs of the frames."""
    assert flags.features is not None and flags.position is not None
    at = flags.position[rows]
    device = bev.device
    return {
        "bev": flags.features["bev"][at].to(device).to(bev.dtype),
        "registers": flags.features["registers"][at].to(device).to(registers.dtype),
        "speed": flags.features["speed"][at].to(device).float().reshape(-1, 1),
        "target_points": flags.features["target_points"][at].to(device).float(),
    }


def batch_loss(
    policy: Any,
    batch: Mapping[str, Any],
    frames: RowFlags,
    rollouts: RowFlags | None,
    rollout_rows: np.ndarray,
    cfg: DecoderTrainingConfig,
    template: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Loss of one batch.

    Args:
        policy: The planner.
        batch: Collated frame items with ``row``, ``camera``, ``speed`` and ``target_points``.
        frames: The frame rows.
        rollouts: The rollout rows, or None for a run on frames only.
        rollout_rows: Row numbers of the rollout rows of this batch.
        cfg: Settings of the run.
        template: Footprint sample points on the device.

    Returns:
        The loss and its terms.
    """
    import torch

    device = template.device
    mixed = cfg.optim.mixed_precision and device.type == "cuda"
    target = _targets(frames, np.asarray(batch["row"], np.int64), device)
    bev, registers = backbone_features(policy, batch["camera"].to(device, non_blocking=True), mixed)
    speed = batch["speed"].to(device).float().reshape(-1, 1)
    target_points = batch["target_points"].to(device).float()
    road_users = None
    if rollouts is not None:
        part = _rollout_part(rollouts, rollout_rows, bev, registers)
        bev, registers = torch.cat([bev, part["bev"]]), torch.cat([registers, part["registers"]])
        speed, target_points = torch.cat([speed, part["speed"]]), torch.cat([target_points, part["target_points"]])
        extra = _targets(rollouts, rollout_rows, device)
        target = {name: torch.cat([target[name], extra[name]]) for name in target}
        if cfg.loss.road_user_weight > 0:
            boxes = torch.as_tensor(rollouts.store.fields["road_user_boxes"][rollout_rows], device=device).float()
            mask = np.asarray(rollouts.store.fields["road_user_mask"])[rollout_rows].astype(np.int64)
            road_users = {"boxes": boxes, "hinge_on": torch.as_tensor((mask & HINGE_OFF_BITS) == 0, device=device)}
    output = decode(policy, bev.float(), registers.float(), speed, target_points, mixed)
    return decoder_loss(output, target, target, template, cfg.loss, road_users)


def save_decoder(policy: Any, names: Sequence[str], path: str) -> None:
    """Save the weights of the planning decoder.

    Args:
        policy: The planner.
        names: Names of the trained parameters.
        path: Output file; a mapping from parameter name to CPU tensor.
    """
    import torch

    params = dict(policy.named_parameters())
    torch.save({name: params[name].detach().cpu().clone() for name in names}, path)


def _log_line(step: int, total: int, rate: float, loss: float, parts: Mapping[str, float], grad_norm: float) -> str:
    """One line of the training log."""
    terms = " ".join(f"{name} {value:.5f}" for name, value in parts.items())
    return f"step {step}/{total} lr {rate:.2e} loss {loss:.5f} {terms} grad_norm {grad_norm:.3f}"


def batch_stream(
    cache: Any, frames: RowFlags, rollouts: RowFlags | None, cfg: DecoderTrainingConfig, workers: int
) -> Iterator[tuple[Mapping[str, Any], np.ndarray]]:
    """Batches of a run in the order of the seeded samplers.

    Args:
        cache: The frame cache.
        frames: The frame rows.
        rollouts: The rollout rows, or None for a run on frames only.
        cfg: Settings of the run.
        workers: Loader processes for the frames.

    Returns:
        Per training step, the collated frame items and the row numbers of the rollout rows.
    """
    import torch

    dataset = frame_rows_dataset(cache, frames.store.fields["dataset_index"], frames.store.key)
    count = cfg.optim.steps + DISCARDED_DRAWS
    sampler = FrameBatchSampler(frames.usable, np.nonzero(frames.active)[0], cfg.batch, count, cfg.optim.seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )
    rng = np.random.default_rng(cfg.optim.seed + ROLLOUT_SEED_OFFSET)
    for number, batch in enumerate(loader):
        drawn = np.zeros(0, np.int64)
        if rollouts is not None:
            drawn = draw_rollout_rows(rng, rollouts.near, rollouts.usable, cfg.batch)
        if number >= DISCARDED_DRAWS:
            yield batch, drawn


def _withheld(store: RowStore, cfg: DecoderTrainingConfig, listed: Sequence[str] | None, out_dir: str) -> list[str]:
    """Withheld rollout scenes: the given list, else a seeded choice; written to the output directory."""
    scenes = list(listed) if listed is not None else choose_withheld_scenes(
        store.fields["scene"], store.fields["failure"], cfg.withheld_fraction, cfg.optim.seed
    )
    with open(os.path.join(out_dir, "withheld_scenes.txt"), "w") as f:
        f.writelines(f"{name}\n" for name in scenes)
    return scenes


def train(
    policy: Any,
    cache: Any,
    frames_dir: str,
    out_dir: str,
    cfg: DecoderTrainingConfig,
    rollouts_dir: str | None = None,
    features_dir: str | None = None,
    withheld_scenes: Sequence[str] | None = None,
    workers: int = 12,
) -> None:
    """Train the decoder with the settings of one run and save its weights at the checkpoint steps.

    Args:
        policy: The planner with the public weights (``planner.load_policy``).
        cache: The frame cache (``data.open_frame_cache``).
        frames_dir: Directory of the frame rows.
        out_dir: Output directory for ``decoder_step_<k>.pt``, ``train_log.jsonl`` and ``config.json``.
        cfg: Settings of the run.
        rollouts_dir: Directory of the rollout rows (runs with rollouts).
        features_dir: Directory of the recorded rollout features (runs with rollouts).
        withheld_scenes: Rollout scenes that are never trained; chosen by ``choose_withheld_scenes`` when None.
        workers: Loader processes for the frames.
    """
    import torch

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=1)
    optim = cfg.optim
    torch.manual_seed(optim.seed)
    np.random.seed(optim.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    names = freeze_all_but_decoder(policy)
    params = dict(policy.named_parameters())
    trainable = [params[name] for name in names]
    frames = prepare_frames(RowStore(frames_dir), cfg.loss.boundary_margin_m)
    rollouts = None
    if cfg.uses_rollouts:
        store = RowStore(str(rollouts_dir))
        scenes = _withheld(store, cfg, withheld_scenes, out_dir)
        rollouts = prepare_rollouts(store, str(features_dir), cfg.loss.boundary_margin_m, scenes)
    template = torch.tensor(footprint_template(), dtype=torch.float32, device=trainable[0].device)
    optimizer = torch.optim.AdamW(trainable, lr=optim.learning_rate, weight_decay=optim.weight_decay)
    batches = batch_stream(cache, frames, rollouts, cfg, workers)
    with open(os.path.join(out_dir, "train_log.jsonl"), "w") as log:
        for step, (batch, drawn) in enumerate(batches):
            rate = learning_rate(step, optim.steps, optim.learning_rate, optim.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            loss, parts = batch_loss(policy, batch, frames, rollouts, drawn, cfg, template)
            if not math.isfinite(float(loss.detach())):
                raise RuntimeError(f"non-finite loss at step {step}: {parts}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, optim.clip_norm))
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"non-finite gradient at step {step}")
            optimizer.step()
            if step % optim.log_every == 0 or step == optim.steps - 1:
                record = {"step": step, "lr": rate, "loss": float(loss.detach()), **parts, "grad_norm": grad_norm}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(_log_line(step, optim.steps, rate, record["loss"], parts, grad_norm), flush=True)
            if step + 1 in optim.checkpoint_steps:
                save_decoder(policy, names, os.path.join(out_dir, f"decoder_step_{step + 1}.pt"))


def interpolate(
    public: Mapping[str, torch.Tensor], trained: Mapping[str, torch.Tensor], factor: float
) -> dict[str, torch.Tensor]:
    """Interpolate trained weights with the public ones.

    Args:
        public: Public weights by parameter name.
        trained: Trained weights by parameter name.
        factor: Share of the trained weights; in (0, 1].

    Returns:
        ``public + factor * (trained - public)`` for every name of ``trained``; the trained tensors themselves for
        factor 1, which the sum would not reproduce bit for bit.
    """
    if not 0.0 < float(factor) <= 1.0:
        raise ValueError(f"interpolation factor {factor}: must lie in (0, 1]")
    if float(factor) == 1.0:
        return {name: trained[name] for name in trained}
    return {name: public[name] + factor * (trained[name] - public[name]) for name in trained}


def _state_dict(checkpoint: Any) -> tuple[dict[str, Any], bool]:
    """State dict of a loaded checkpoint and whether it is a Lightning checkpoint (keys prefixed with ``policy.``)."""
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("state_dict"), dict):
        return checkpoint["state_dict"], True
    return checkpoint, False


def file_keys(state: Mapping[str, Any], lightning: bool, names: Mapping[str, Any]) -> dict[str, str]:
    """Key of every decoder parameter in a checkpoint file.

    Args:
        state: State dict of the checkpoint file.
        lightning: The file is a Lightning checkpoint, whose keys carry a leading ``policy.``.
        names: Parameter names of the planner (``planning_decoder.*``).

    Returns:
        Mapping from parameter name to file key.
    """
    by_name = {(key[len("policy.") :] if lightning and key.startswith("policy.") else key): key for key in state}
    missing = sorted(name for name in names if name not in by_name)
    foreign = sorted(name for name in names if not name.startswith(DECODER_PREFIX))
    if missing or foreign:
        raise ValueError(f"weights do not match the checkpoint: missing {missing[:3]}, not decoder {foreign[:3]}")
    return {name: by_name[name] for name in names}


def export_decoder(public_checkpoint: str, trained_weights: str, factor: float, out_path: str) -> dict[str, Any]:
    """Write the public checkpoint with interpolated decoder weights.

    Args:
        public_checkpoint: Checkpoint file of the public planner.
        trained_weights: File written by the training loop (``decoder_step_<k>.pt``).
        factor: Interpolation factor.
        out_path: Output checkpoint; ``config.yaml`` of the public checkpoint is copied next to it when present.

    Returns:
        Summary with the number of replaced tensors and the output path.
    """
    import torch

    checkpoint = torch.load(public_checkpoint, map_location="cpu", weights_only=False)
    trained = torch.load(trained_weights, map_location="cpu", weights_only=True)
    state, lightning = _state_dict(checkpoint)
    keys = file_keys(state, lightning, trained)
    public = {name: state[key] for name, key in keys.items()}
    for name, tensor in trained.items():
        ours, theirs = (tuple(tensor.shape), tensor.dtype), (tuple(public[name].shape), public[name].dtype)
        if ours != theirs:
            raise ValueError(f"{name}: trained {ours}, public {theirs}")
    for name, tensor in interpolate(public, trained, factor).items():
        state[keys[name]] = tensor.detach().to("cpu", dtype=public[name].dtype).clone()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(checkpoint, out_path)
    config = os.path.join(os.path.dirname(os.path.abspath(public_checkpoint)), "config.yaml")
    target = os.path.join(os.path.dirname(os.path.abspath(out_path)), "config.yaml")
    if os.path.isfile(config) and os.path.abspath(config) != target:
        shutil.copy2(config, target)
    return {"path": out_path, "replaced": len(keys), "tensors": len(state), "factor": float(factor)}
