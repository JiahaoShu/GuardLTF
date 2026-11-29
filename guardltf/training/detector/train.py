# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Training of the near-field detector and its evaluation on the test log files.

Loss: binary cross-entropy on every ordered output, class-balanced over the gap classes (below 2 m, 2-3, 3-4, 4-5,
5-6, 6-8, 8-10, 10-15, from 15 m or free) with one weight per frame, so that all outputs see the same re-weighted
frames. The data are split by log file; the checkpoint with the lowest validation loss is kept as `best.pt`. The
training never reads the test frames.

Decision rule: the road counts as free when the logit of the output "gap of at least d_f" exceeds a threshold
(d_f = 8 m, threshold 3.5). Reported on the standstill frames (ego speed below 0.5 m/s) of the test log files:

    frames with a vehicle within 5 m that are reported free        (a wrong grant of the free-space creep)
    frames without a vehicle within 10 m that are reported free    (how often the creep is available)
    area under the curve of the deciding output

The validation log files give the thresholds at which a set share of the frames with a near vehicle is reported
free; the operating point was chosen from them.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from guardltf.config import DetectorConfig
from guardltf.training.detector import dataset as ds
from guardltf.training.detector import model as md
from guardltf.training.detector.labels import HEAD_DISTANCES_M, class_weights, gap_class, ordered_targets

STANDSTILL_SPEED_MPS = 0.5  # a frame is a standstill frame when the ego is slower than this
CREEP_SPEED_MPS = 3.0  # creeping frames lie between the standstill speed and this speed
FREE_DISTANCE_M = DetectorConfig().free_distance_m  # d_f = 8 m: the output "gap of at least 8 m" decides
LOGIT_THRESHOLD = DetectorConfig().logit_threshold  # 3.5: the road counts as free when that logit exceeds this
NEAR_M = 5.0  # "a vehicle within 5 m"
FAR_M = 10.0  # "no vehicle within 10 m"
_DATA_KEYS = ("camera", "frame_wh", "crop", "out_wh", "margin", "gap_cap", "corridor_range")


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters; the defaults are those of the detector of GuardLTF."""

    epochs: int = 6
    batch: int = 128
    lr: float = 6e-5  # AdamW learning rate of the encoder
    head_lr_mult: float = 10.0  # the head trains with lr x this
    weight_decay: float = 0.01
    warmup_steps: int = 300  # linear warm-up, at most a tenth of all steps; cosine decay afterwards
    max_class_weight: float = 30.0  # cap on the ratio of the largest to the smallest class weight
    grad_clip: float = 5.0  # gradient-norm clip
    seed: int = 0
    val_batch: int = 512
    max_ram_gb: float = 150.0  # refuse to hold more image data than this in memory


@dataclasses.dataclass
class TrainData:
    """Training and validation frames in memory."""

    x_train: np.ndarray  # uint8 [n, H, W, 3]
    y_train: np.ndarray  # float32 [n, K] ordered targets
    w_train: np.ndarray  # float32 [n] frame weights
    x_val: np.ndarray
    gap_val: np.ndarray  # m, inf = free
    w_val: np.ndarray  # float64 [n]; the training class weights applied to the validation frames
    weights_per_class: np.ndarray


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Learning-rate factor of a step: linear warm-up, then a cosine decay to zero at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def validation_report(logits: np.ndarray, gap: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
    """Validation numbers of one epoch.

    Args:
        logits: [n, K] ordered logits of the validation frames.
        gap: [n] true gaps, m.
        weights: [n] frame weights (the class weights of the training set).

    Returns:
        `loss` (weighted cross-entropy, selects the checkpoint), `loss_unweighted` and `auc` per output.
    """
    targets = ordered_targets(gap)
    z = logits.astype(np.float64)
    bce = (np.maximum(z, 0.0) - z * targets + np.log1p(np.exp(-np.abs(z)))).mean(axis=1)
    return {
        "loss": float((bce * weights).sum() / weights.sum()),
        "loss_unweighted": float(bce.mean()),
        "auc": [round(auc(z[:, k], targets[:, k]), 4) for k in range(z.shape[1])],
    }


def load_train_data(index: ds.FrameIndex, masks: Mapping[str, np.ndarray], cfg: TrainConfig) -> TrainData:
    """Load the training and validation frames with their targets and class-balanced weights.

    Raises:
        ValueError: If the data set does not fit the detector (gap cap, asymmetric crop, no shared gap class).
    """
    if index.cfg["gap_cap"] < HEAD_DISTANCES_M[-1]:
        raise ValueError(f"the data set caps gaps at {index.cfg['gap_cap']} m, below the largest head distance")
    crop, frame_width = index.cfg["crop"], index.cfg["frame_wh"][0]
    if abs(crop[0] + crop[2] - frame_width) > 2:
        raise ValueError(f"the crop {crop} is not symmetric about the centre column: a mirror would move the corridor")
    train, val = np.nonzero(masks["train"])[0], np.nonzero(masks["val"])[0]
    gap = index["gap_m"]
    classes = gap_class(gap)
    per_class = class_weights(classes[train], len(HEAD_DISTANCES_M) + 1, cfg.max_class_weight)
    w_val = per_class[classes[val]].astype(np.float64)
    if w_val.sum() <= 0:
        raise ValueError("every validation frame has weight 0: no gap class is shared with the training frames")
    x_train = ds.load_images(index, train, cfg.max_ram_gb)
    x_val = ds.load_images(index, val, cfg.max_ram_gb - x_train.nbytes / 1e9)
    w_train = per_class[classes[train]].astype(np.float32)
    return TrainData(x_train, ordered_targets(gap[train]), w_train, x_val, gap[val], w_val, per_class)


def make_optimizer(
    model: md.GapNet, cfg: TrainConfig, total_steps: int
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """AdamW with a larger learning rate for the head, linear warm-up and cosine decay."""
    encoder = [p for name, p in model.named_parameters() if name.startswith("backbone.")]
    groups = [{"params": encoder, "lr": cfg.lr}, {"params": model.head_parameters(), "lr": cfg.lr * cfg.head_lr_mult}]
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    warmup = min(cfg.warmup_steps, max(1, total_steps // 10))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, warmup, total_steps))
    return optimizer, schedule


def train_epoch(
    model: md.GapNet,
    data: TrainData,
    order: np.ndarray,
    optimizer: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler,
    generator: torch.Generator,
    cfg: TrainConfig,
) -> float:
    """One pass over the training frames in the given order (the last incomplete batch is dropped).

    Returns:
        The weighted training loss of the epoch.
    """
    device = generator.device
    model.train()
    loss_sum = weight_sum = 0.0
    for start in range(0, len(order) - cfg.batch + 1, cfg.batch):
        rows = np.sort(order[start : start + cfg.batch])
        x = md.augment(md.to_float(data.x_train[rows], device), generator)
        y = torch.from_numpy(data.y_train[rows]).to(device)
        w = torch.from_numpy(data.w_train[rows]).to(device)
        with md.autocast(device, scaler.is_enabled()):
            logits = model(x)
        num, den = md.weighted_bce(logits, y, w)
        loss = num / den
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        loss_sum += float(num.detach())
        weight_sum += float(den.detach())
    return loss_sum / max(weight_sum, 1e-12)


def _read_splits(
    index: ds.FrameIndex, split_files: Mapping[str, str]
) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
    """Log ids and frame masks of the three splits; overlapping lists are an error."""
    logs = {name: ds.read_log_list(split_files[name]) for name in ds.SPLIT_NAMES}
    return logs, ds.split_masks(index["log"], logs)


def fit(
    model: md.GapNet,
    data: TrainData,
    cfg: TrainConfig,
    meta: Mapping[str, Any],
    out_dir: str,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the epochs and write `best.pt` (lowest validation loss), `last.pt` and `train_log.jsonl`.

    Args:
        model: The detector, on its device.
        data: Training and validation frames.
        cfg: Hyperparameters.
        meta: Description stored with every checkpoint.
        out_dir: Output directory.
        log: Receives one line per epoch.

    Returns:
        `loss` and `epoch` of the best checkpoint.
    """
    device = next(model.parameters()).device
    steps_per_epoch = len(data.x_train) // cfg.batch
    if steps_per_epoch < 1:
        raise ValueError(f"{len(data.x_train)} training frames are fewer than one batch of {cfg.batch}")
    rng = np.random.default_rng(cfg.seed)
    optimizer, schedule = make_optimizer(model, cfg, steps_per_epoch * cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    best = {"loss": math.inf, "epoch": -1}
    log_path = os.path.join(out_dir, "train_log.jsonl")
    open(log_path, "w").close()
    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(len(data.x_train))
        train_loss = train_epoch(model, data, order, optimizer, schedule, scaler, generator, cfg)
        report = validation_report(md.predict(model, data.x_val, device, cfg.val_batch), data.gap_val, data.w_val)
        stamped = {**meta, "epoch": epoch, "val": report}
        if report["loss"] < best["loss"]:
            best = {"loss": report["loss"], "epoch": epoch}
            md.save_checkpoint(os.path.join(out_dir, "best.pt"), model, stamped)
        md.save_checkpoint(os.path.join(out_dir, "last.pt"), model, stamped)
        record = {"epoch": epoch, "train_loss": round(train_loss, 5), "val": report, "best_so_far": best}
        with open(log_path, "a") as fh:
            fh.write(json.dumps(record) + "\n")
        log(f"epoch {epoch}/{cfg.epochs}: train loss {train_loss:.4f}, validation loss {report['loss']:.4f}")
    return best


def train(
    data_dirs: list[str],
    split_files: Mapping[str, str],
    out_dir: str,
    cfg: TrainConfig | None = None,
    weights: str = md.ENCODER_WEIGHTS,
    device: str = "auto",
    backbone: nn.Module | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train the detector on the training log files and select the checkpoint on the validation log files.

    Args:
        data_dirs: Data set directories.
        split_files: Files with the log ids of `train`, `val` and `test` (the test list is used for the overlap
            check only).
        out_dir: Output directory; receives `best.pt`, `last.pt`, `train_log.jsonl` and `train_summary.json`.
        cfg: Hyperparameters (default: those of the detector of GuardLTF).
        weights: SegFormer checkpoint of the encoder.
        device: `auto`, `cpu` or a CUDA device.
        backbone: An already built encoder to use instead of the SegFormer checkpoint.
        log: Receives one line per epoch.

    Returns:
        The summary: best validation loss and its epoch, number of frames.
    """
    cfg = cfg or TrainConfig()
    index = ds.load_index(data_dirs)
    logs, masks = _read_splits(index, split_files)
    data = load_train_data(index, masks, cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    target = md.pick_device(device)
    torch.backends.cudnn.benchmark = target.type == "cuda"
    model = md.GapNet(backbone if backbone is not None else md.SegformerEncoder(weights)).to(target)
    meta = {
        **md.describe(model, weights),
        "image_hw": list(index.image_hw),
        "data_cfg": index.cfg,
        **{f"{name}_logs": sorted(logs[name]) for name in ds.SPLIT_NAMES},
        "class_weights": data.weights_per_class.tolist(),
        "train_cfg": dataclasses.asdict(cfg),
    }
    os.makedirs(out_dir, exist_ok=True)
    best = fit(model, data, cfg, meta, out_dir, log)
    summary = {"best": best, "epochs": cfg.epochs, "n_train": len(data.x_train), "n_val": len(data.x_val)}
    with open(os.path.join(out_dir, "train_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    return summary


def standstill(speed: np.ndarray) -> np.ndarray:
    """Mask of the standstill frames: ego speed below 0.5 m/s."""
    return np.abs(np.asarray(speed, dtype=np.float64)) < STANDSTILL_SPEED_MPS


def creeping(speed: np.ndarray) -> np.ndarray:
    """Mask of the creeping frames: ego speed from 0.5 m/s to 3 m/s."""
    v = np.abs(np.asarray(speed, dtype=np.float64))
    return (v >= STANDSTILL_SPEED_MPS) & (v <= CREEP_SPEED_MPS)


def reports_free(
    logits: np.ndarray,
    distances: Sequence[float] = HEAD_DISTANCES_M,
    free_distance_m: float = FREE_DISTANCE_M,
    threshold: float = LOGIT_THRESHOLD,
) -> np.ndarray:
    """The decision rule of the detector.

    Args:
        logits: [n, K] ordered logits.
        distances: The head distances.
        free_distance_m: Distance of the deciding output; must be a head distance.
        threshold: Logit threshold.

    Returns:
        Boolean [n]: True where the logit of "gap of at least free_distance_m" exceeds the threshold.
    """
    head = [float(d) for d in distances].index(float(free_distance_m))
    return np.asarray(logits, dtype=np.float64)[:, head] > threshold


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve: the probability that a positive outranks a negative, ties counting half.

    Returns:
        The area, or nan when one of the classes is empty.
    """
    s = np.asarray(scores, dtype=np.float64)
    positive = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]  # average rank, 1-based
    return float((rank[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def validation_threshold(near_logits: np.ndarray, target: float) -> float | None:
    """Smallest threshold that reports at most floor(target x n) of n frames with a near vehicle free.

    Args:
        near_logits: Logits of the deciding output on validation frames with a vehicle within the near distance.
        target: Allowed share of such frames reported free.

    Returns:
        The threshold (-inf when every frame may be reported free); None without any frame.
    """
    ranked = np.sort(np.asarray(near_logits, dtype=np.float64))[::-1]
    if len(ranked) == 0:
        return None
    allowed = int(math.floor(target * len(ranked) + 1e-9))
    return -math.inf if allowed >= len(ranked) else float(ranked[allowed])


def validation_thresholds(
    logits: np.ndarray, gap: np.ndarray, speed: np.ndarray, targets: Sequence[float] = (0.005, 0.01)
) -> dict[str, dict[str, float | None]]:
    """Thresholds from the validation frames, per speed range and target share.

    Returns:
        `{"all" | "standstill" | "creeping": {"<target>": threshold}}` for the 8 m output and vehicles within 5 m.
    """
    head = HEAD_DISTANCES_M.index(FREE_DISTANCE_M)
    near = np.asarray(gap) < NEAR_M
    ranges = {"all": np.ones(len(near), dtype=bool), "standstill": standstill(speed), "creeping": creeping(speed)}
    return {
        name: {f"{target:g}": validation_threshold(logits[mask & near, head], target) for target in targets}
        for name, mask in ranges.items()
    }


def detector_table(logits: np.ndarray, gap: np.ndarray, speed: np.ndarray) -> dict[str, Any]:
    """The numbers of the detector's table on a set of frames (the test frames).

    Args:
        logits: [n, K] ordered logits.
        gap: [n] true gap ahead of the bumper, m (inf when the corridor is free).
        speed: [n] ego speed, m/s.

    Returns:
        Counts on the standstill frames: `near_frames` (a vehicle within 5 m) and `near_reported_free`,
        `far_frames` (no vehicle within 10 m) and `far_reported_free`, and `auc` of the deciding output.
    """
    gap = np.asarray(gap, dtype=np.float64)
    still = standstill(speed)
    free = reports_free(logits)
    near, far = still & (gap < NEAR_M), still & (gap >= FAR_M)
    head = HEAD_DISTANCES_M.index(FREE_DISTANCE_M)
    targets = ordered_targets(gap)
    return {
        "free_distance_m": FREE_DISTANCE_M,
        "logit_threshold": LOGIT_THRESHOLD,
        "frames": int(len(gap)),
        "standstill_frames": int(still.sum()),
        "near_frames": int(near.sum()),
        "near_reported_free": int((near & free).sum()),
        "far_frames": int(far.sum()),
        "far_reported_free": int((far & free).sum()),
        "auc": auc(np.asarray(logits)[still, head], targets[still, head]),
    }


def format_table(table: Mapping[str, Any]) -> str:
    """The table as text, one line per result row of Table 5 of the report."""
    near_share = 100.0 * table["near_reported_free"] / max(1, table["near_frames"])
    far_share = 100.0 * table["far_reported_free"] / max(1, table["far_frames"])
    return "\n".join(
        [
            f"Standstill test frames with a vehicle within {NEAR_M:g} m, reported free: "
            f"{table['near_reported_free']} of {table['near_frames']} ({near_share:.2f} %)",
            f"Standstill test frames without a vehicle within {FAR_M:g} m, reported free: "
            f"{table['far_reported_free']} of {table['far_frames']} ({far_share:.0f} %)",
            f"Area under the curve of the output on standstill test frames: {table['auc']:.3f}",
        ]
    )


def save_scores(path: str, scores: Mapping[str, np.ndarray]) -> None:
    """Store logits and labels of the validation and test frames (`.npz`), so the table can be recomputed."""
    np.savez(path + ".tmp.npz", **scores)
    os.replace(path + ".tmp.npz", path)


def report_from_scores(path: str) -> dict[str, Any]:
    """Recompute the table and the validation thresholds from stored scores; needs neither model nor images.

    Args:
        path: File written by `save_scores`.

    Returns:
        `{"table": ..., "validation_thresholds": ...}`.
    """
    stored = np.load(path, allow_pickle=False)
    if [float(d) for d in stored["thresholds_m"]] != list(HEAD_DISTANCES_M):
        raise ValueError(f"{path} holds the outputs {stored['thresholds_m'].tolist()}, expected {HEAD_DISTANCES_M}")
    return {
        "table": detector_table(stored["z_test"], stored["test_gap"], stored["test_speed"]),
        "validation_thresholds": validation_thresholds(stored["z_val"], stored["val_gap"], stored["val_speed"]),
    }


def _score_frames(
    model: torch.nn.Module, index: ds.FrameIndex, mask: np.ndarray, name: str, device: torch.device, batch: int
) -> dict[str, np.ndarray]:
    """Logits and labels of the frames of one split, as entries of the scores file."""
    rows = np.nonzero(mask)[0]
    logits = md.predict(model, ds.load_images(index, rows), device, batch)
    rollout = np.asarray([f"{run}/{rid}" for run, rid in zip(index["run"][rows], index["rollout_id"][rows])])
    return {
        f"z_{name}": logits,
        f"{name}_gap": index["gap_m"][rows],
        f"{name}_speed": index["ego_speed"][rows],
        f"{name}_log": index["log"][rows].astype(str),
        f"{name}_rollout": rollout,
        f"{name}_frame": index["frame"][rows],
    }


def evaluate(
    data_dirs: Sequence[str],
    checkpoint: str,
    split_files: Mapping[str, str],
    out_dir: str,
    weights: str | None = None,
    device: str = "auto",
    batch: int = 512,
    backbone: torch.nn.Module | None = None,
) -> dict[str, Any]:
    """Score the validation and test frames with a checkpoint and write `scores.npz` and `report.json`.

    Args:
        data_dirs: Data set directories.
        checkpoint: Training checkpoint (`best.pt`).
        split_files: Files with the log ids of `val` and `test`.
        out_dir: Output directory.
        weights: SegFormer checkpoint that supplies the encoder architecture (default: the recorded one).
        device: `auto`, `cpu` or a CUDA device.
        batch: Images per forward pass.
        backbone: An already built encoder to use instead.

    Returns:
        `{"table": ..., "validation_thresholds": ...}`.

    Raises:
        SplitError: If the test log files overlap the log files the checkpoint was trained or selected on.
        DataError: If the data set was built with other settings than the checkpoint's training data.
    """
    model, meta = md.load_checkpoint(checkpoint, weights, backbone)
    logs = {name: ds.read_log_list(split_files[name]) for name in ("val", "test")}
    ds.check_disjoint({"train (checkpoint)": meta["train_logs"], "val": logs["val"], "test": logs["test"]})
    ds.check_disjoint({"validation (checkpoint)": meta["val_logs"], "test": logs["test"]})
    index = ds.load_index(data_dirs)
    differing = [key for key in _DATA_KEYS if meta["data_cfg"].get(key) != index.cfg.get(key)]
    if differing:
        raise ds.DataError(f"the data set differs from the checkpoint's training data in {differing}")
    masks = ds.split_masks(index["log"], logs)
    dev = md.pick_device(device)
    model = model.to(dev)
    scores: dict[str, np.ndarray] = {"thresholds_m": np.asarray(meta["thresholds_m"], dtype=np.float64)}
    for name in ("val", "test"):
        scores.update(_score_frames(model, index, masks[name], name, dev, batch))
    os.makedirs(out_dir, exist_ok=True)
    save_scores(os.path.join(out_dir, "scores.npz"), scores)
    report = report_from_scores(os.path.join(out_dir, "scores.npz"))
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    return report
