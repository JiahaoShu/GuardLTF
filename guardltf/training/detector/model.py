# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Network of the near-field detector, a SegFormer MiT-B0 encoder with a head of ordered outputs, and its export.

    image uint8 RGB [B, H, W, 3] -> float in 0..1 [B, 3, H, W] -> (x - mean) / std -> encoder (4 feature maps)
    head: 1x1 convolutions of the two coarsest maps (strides 16 and 32), joined at stride 16, a 3x3 convolution,
          average pooling to a fixed 4 x 7 grid (positions are kept: where a vehicle is decides how far it is),
          and two linear layers -> K raw values
    ordered outputs: logit_0 = raw_0, logit_k = logit_(k-1) - softplus(raw_k), so "gap of at least d_k" is never
          more likely than "gap of at least d_(k-1)".

The export writes the TorchScript module and the meta file the driver loads. Input of the exported module: uint8
[1, 3, 256, 448], RGB, channel first; output: float32 [1, K] ordered logits. The division by 255 and the mean / std
normalisation happen inside the module, so the driver hands over exactly the uint8 crop the data set stores. The meta
file (`<name>.meta.json`) carries the format name, the input convention, the head distances, the camera, the frame
size, the crop, the input size and the sha256 of the TorchScript file; `guardltf.detector` refuses a meta file whose
sha256 is not that of its module.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from guardltf.training.detector.labels import HEAD_DISTANCES_M

ENCODER_WEIGHTS = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
"""Public checkpoint the encoder is initialised from (a Hugging Face id, or a local directory holding it)."""
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

META_FORMAT = "nfd_ts_v1"  # format name of the meta file, as checked by `guardltf.detector`
INPUT_FORM = "uint8_nchw_rgb"
_RESIZE = (
    "crop frame[v0:v1, u0:u1] -> float32 -> torch.nn.functional.interpolate(mode='bilinear', antialias=True, "
    "align_corners=False) on the CPU -> round -> clamp 0..255 -> uint8"
)


class SegformerEncoder(nn.Module):
    """The MiT encoder of a SegFormer checkpoint; `forward` returns its four stage maps (strides 4, 8, 16, 32)."""

    def __init__(self, weights: str = ENCODER_WEIGHTS) -> None:
        """Load the encoder.

        Args:
            weights: Hugging Face id of the checkpoint, or a local directory; a directory is read without any
                network access.
        """
        super().__init__()
        from transformers import SegformerForSemanticSegmentation

        full = SegformerForSemanticSegmentation.from_pretrained(weights, local_files_only=os.path.isdir(weights))
        self.enc = full.segformer
        self.dims = [int(v) for v in full.config.hidden_sizes]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        states = self.enc(pixel_values=x, output_hidden_states=True).hidden_states
        if states is None or len(states) != len(self.dims):
            raise RuntimeError(f"the encoder returned {None if states is None else len(states)} stage maps")
        return list(states)


def ordered_logits(raw: torch.Tensor) -> torch.Tensor:
    """Turn raw head values [B, K] into logits that never increase along K."""
    return torch.cat([raw[:, :1], raw[:, :1] - torch.cumsum(F.softplus(raw[:, 1:]), dim=1)], dim=1)


def _reduce(channels: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(channels, width, 1, bias=False), nn.GroupNorm(8, width), nn.GELU())


class GapNet(nn.Module):
    """Encoder plus the head of ordered outputs "the gap ahead of the bumper is at least d_k"."""

    def __init__(
        self, backbone: nn.Module, n_out: int = len(HEAD_DISTANCES_M), width: int = 128, grid: tuple[int, int] = (4, 7)
    ) -> None:
        """Build the head on an encoder.

        Args:
            backbone: Module with `dims` (channels of its stage maps) whose forward returns the stage maps.
            n_out: Number of ordered outputs K.
            width: Channels of the head.
            grid: (rows, columns) of the pooled feature map.
        """
        super().__init__()
        self.backbone = backbone
        self.r3 = _reduce(backbone.dims[-2], width)  # stride-16 map
        self.r4 = _reduce(backbone.dims[-1], width)  # stride-32 map
        mix = nn.Conv2d(2 * width, width, 3, padding=1, bias=False)
        self.mix = nn.Sequential(mix, nn.GroupNorm(8, width), nn.GELU())
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.1), nn.Linear(width * grid[0] * grid[1], 256), nn.GELU(), nn.Linear(256, n_out)
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))
        last = self.fc[-1]
        nn.init.zeros_(last.weight)  # start at logit_0 = 0 with small steps down (softplus(-4) = 0.018)
        with torch.no_grad():
            last.bias.fill_(-4.0)
            last.bias[0] = 0.0

    def head_parameters(self) -> list[nn.Parameter]:
        """Parameters outside the encoder (they train with a larger learning rate)."""
        return [p for name, p in self.named_parameters() if not name.startswith("backbone.")]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Ordered logits [B, K] for float images [B, 3, H, W], RGB in 0..1."""
        maps = self.backbone((x - self.mean) / self.std)
        fine = self.r3(maps[-2])
        coarse = F.interpolate(self.r4(maps[-1]), size=fine.shape[-2:], mode="bilinear", align_corners=False)
        raw = self.fc(self.pool(self.mix(torch.cat([fine, coarse], dim=1))))
        return ordered_logits(raw.float())


def to_float(images: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 images [B, H, W, 3] -> float [B, 3, H, W] in 0..1 on the device."""
    t = images if torch.is_tensor(images) else torch.from_numpy(images)
    return t.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)


def augment(
    x: torch.Tensor,
    generator: torch.Generator,
    shift_px: tuple[float, float] = (8.0, 2.0),
    zoom: float = 0.02,
    jitter: float = 0.2,
) -> torch.Tensor:
    """Training augmentation of float images [B, 3, H, W] in 0..1, one draw per image.

    One bilinear resampling applies a horizontal mirror with probability 0.5, a zoom of 1 +- `zoom` and a shift of
    up to `shift_px` (across, down). The mirror keeps the label because corridor and crop are symmetric about the
    centre line. Zoom and vertical shift are small because the image row of a vehicle's ground contact is its
    distance. Brightness, contrast and saturation are then scaled by 1 +- `jitter`.

    Args:
        x: The images.
        generator: Random generator on the device of `x`.
        shift_px: Largest shift in pixels (horizontal, vertical).
        zoom: Largest relative zoom.
        jitter: Largest relative change of brightness, contrast and saturation.

    Returns:
        The augmented images, clamped to 0..1.
    """
    b, _, h, w = x.shape

    def draw() -> torch.Tensor:
        """One uniform number in -1..1 per image."""
        return torch.rand(b, device=x.device, generator=generator) * 2.0 - 1.0

    scale = 1.0 + draw() * zoom
    sign = torch.where(draw() < 0.0, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0] = scale * sign
    theta[:, 1, 1] = scale
    theta[:, 0, 2] = draw() * shift_px[0] * 2.0 / w
    theta[:, 1, 2] = draw() * shift_px[1] * 2.0 / h
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    x = x * (1.0 + draw() * jitter).view(b, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * (1.0 + draw() * jitter).view(b, 1, 1, 1) + mean
    grey = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = (x - grey) * (1.0 + draw() * jitter).view(b, 1, 1, 1) + grey
    return x.clamp_(0.0, 1.0)


def weighted_bce(
    logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary cross-entropy over the ordered outputs with one weight per frame.

    Args:
        logits: [B, K].
        targets: [B, K] in {0, 1}.
        weights: [B] frame weights.

    Returns:
        (sum over frames of weight x mean cross-entropy over the outputs, sum of the weights); the loss is their ratio.
    """
    per_frame = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none").mean(dim=1)
    return (per_frame * weights).sum(), weights.sum()


def autocast(device: torch.device, enabled: bool) -> torch.autocast:
    """Half-precision autocast on a GPU; disabled elsewhere."""
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(enabled and device.type == "cuda"))


@torch.no_grad()
def predict(
    model: nn.Module, images: np.ndarray, device: torch.device, batch: int = 512, amp: bool = True
) -> np.ndarray:
    """Ordered logits of stored images.

    Args:
        model: The detector.
        images: uint8 [n, H, W, 3].
        device: Where the model lives.
        batch: Images per forward pass.
        amp: Use half precision on a GPU.

    Returns:
        float32 [n, K].
    """
    model.eval()
    chunks = []
    for start in range(0, len(images), batch):
        with autocast(device, amp):
            logits = model(to_float(images[start : start + batch], device))
        chunks.append(logits.float().cpu().numpy())
    if not chunks:
        raise ValueError("no image to predict on")
    out = np.concatenate(chunks).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError("the network produced non-finite logits")
    return out


def pick_device(name: str = "auto") -> torch.device:
    """`auto` selects the GPU when there is one."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def save_checkpoint(path: str, model: nn.Module, meta: dict[str, Any]) -> None:
    """Save the weights with a JSON-clean description, so that `torch.load(weights_only=True)` reads the file."""
    clean = json.loads(json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    torch.save({"state": model.state_dict(), "meta": clean}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_checkpoint(
    path: str, weights: str | None = None, backbone: nn.Module | None = None
) -> tuple[GapNet, dict[str, Any]]:
    """Rebuild the detector of a training checkpoint, on the CPU and in evaluation mode.

    Args:
        path: Checkpoint written by `save_checkpoint`.
        weights: SegFormer checkpoint that supplies the encoder architecture (default: the one recorded at
            training time); its values are overwritten.
        backbone: An already built encoder to use instead.

    Returns:
        (model, description stored with the checkpoint).
    """
    stored = torch.load(path, map_location="cpu", weights_only=True)
    meta = stored["meta"]
    if backbone is None:
        backbone = SegformerEncoder(weights or meta["model"]["weights"])
    model = GapNet(backbone, len(meta["thresholds_m"]))
    model.load_state_dict(stored["state"], strict=True)
    return model.eval(), meta


def describe(model: GapNet, weights: str, distances: Sequence[float] = HEAD_DISTANCES_M) -> dict[str, Any]:
    """Description of a model for its checkpoints: head distances, encoder weights and input normalisation."""
    encoder = {"weights": weights, "dims": list(model.backbone.dims)}
    return {
        "thresholds_m": [float(d) for d in distances],
        "model": {**encoder, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
    }


class ExportError(RuntimeError):
    """The exported module does not reproduce the network it was traced from."""


class Uint8Input(nn.Module):
    """uint8 [B, 3, H, W] RGB -> ordered logits [B, K]; the scale by 1 / 255 here, mean and std inside the network."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float().div(255.0))


def file_sha256(path: str) -> str:
    """sha256 of a file as lower-case hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _network_logits(model: nn.Module, images: torch.Tensor) -> np.ndarray:
    """Logits of the network on uint8 [n, H, W, 3] images, in single precision on the CPU."""
    with torch.no_grad():
        chunks = [model(to_float(images[i : i + 64], torch.device("cpu"))) for i in range(0, len(images), 64)]
    return torch.cat(chunks).float().numpy()


def _module_logits(module: torch.jit.ScriptModule, images: torch.Tensor) -> np.ndarray:
    """Logits of the exported module, frame by frame (it is traced for one frame)."""
    frames = images.permute(0, 3, 1, 2).contiguous()
    with torch.inference_mode():
        return torch.cat([module(frames[i : i + 1]) for i in range(len(frames))]).float().numpy()


def trace_detector(model: GapNet, example: torch.Tensor) -> torch.jit.ScriptModule:
    """Trace the network for one uint8 frame.

    Args:
        model: The detector on the CPU, in evaluation mode.
        example: One frame, uint8 [1, H, W, 3]; the traced module is fixed to this input size.

    Returns:
        The traced module, which takes uint8 [1, 3, H, W].
    """
    with torch.no_grad():
        frame = example.permute(0, 3, 1, 2).contiguous()
        return torch.jit.trace(Uint8Input(model).eval(), frame, strict=False, check_trace=False)


def random_frames(input_hw: tuple[int, int], n: int = 16, seed: int = 0) -> torch.Tensor:
    """uint8 [n, H, W, 3] random frames; the first is all 0 and the second all 255."""
    generator = torch.Generator().manual_seed(seed)
    frames = torch.randint(0, 256, (n, input_hw[0], input_hw[1], 3), dtype=torch.uint8, generator=generator)
    frames[0], frames[1] = 0, 255
    return frames


def check_parity(model: nn.Module, module: torch.jit.ScriptModule, images: torch.Tensor, tol: float) -> float:
    """Compare the exported module with the network.

    Args:
        model: The network.
        module: The exported module.
        images: uint8 [n, H, W, 3].
        tol: Largest allowed absolute difference of a logit.

    Returns:
        The largest absolute difference.

    Raises:
        ExportError: If the outputs differ by more than `tol` or are not finite, ordered logits.
    """
    exported = _module_logits(module, images)
    if not np.isfinite(exported).all() or bool((np.diff(exported, axis=1) > 1e-5).any()):
        raise ExportError("the exported logits are not finite and non-increasing along the outputs")
    difference = float(np.abs(exported - _network_logits(model, images)).max())
    if difference > tol:
        raise ExportError(f"exported module and network differ by {difference:.3g} > {tol:g}")
    return difference


def dataset_frames(data_dirs: Sequence[str], input_hw: tuple[int, int], n: int) -> torch.Tensor:
    """Up to n stored frames, half of them standstill frames, each half spread evenly over the data set."""
    from guardltf.training.detector import dataset as ds
    from guardltf.training.detector.train import standstill

    index = ds.load_index(data_dirs)
    if tuple(index.image_hw) != tuple(input_hw):
        raise ExportError(f"the data set stores {index.image_hw} images, the checkpoint wants {input_hw}")
    still = standstill(index["ego_speed"])
    picked = []
    for pool, count in ((np.nonzero(still)[0], n - n // 2), (np.nonzero(~still)[0], n // 2)):
        if len(pool):
            spread = np.linspace(0, len(pool) - 1, min(count, len(pool))).round().astype(np.int64)
            picked.append(pool[np.unique(spread)])
    return torch.from_numpy(ds.load_images(index, np.concatenate(picked)))


def check_decisions(
    model: nn.Module, module: torch.jit.ScriptModule, images: torch.Tensor, heads: Sequence[float]
) -> int:
    """Check that exported module and network decide alike at the operating point.

    Returns:
        The number of frames compared.

    Raises:
        ExportError: If any frame changes sides.
    """
    from guardltf.training.detector.train import FREE_DISTANCE_M, LOGIT_THRESHOLD

    head = [float(d) for d in heads].index(FREE_DISTANCE_M)
    network_free = _network_logits(model, images)[:, head] > LOGIT_THRESHOLD
    changed = network_free != (_module_logits(module, images)[:, head] > LOGIT_THRESHOLD)
    if changed.any():
        raise ExportError(f"{int(changed.sum())} of {len(images)} frames change sides at the operating point")
    return len(images)


def build_meta(ckpt_meta: dict[str, Any], ts_path: str, checkpoint: str, parity: dict[str, Any]) -> dict[str, Any]:
    """The meta of an exported module.

    Args:
        ckpt_meta: Description stored with the training checkpoint.
        ts_path: The TorchScript file.
        checkpoint: The training checkpoint it was exported from.
        parity: Results of the export checks.

    Returns:
        The content of `<name>.meta.json`.
    """
    data, model = ckpt_meta["data_cfg"], ckpt_meta["model"]
    heads = [float(d) for d in ckpt_meta["thresholds_m"]]
    out_w, out_h = int(data["out_wh"][0]), int(data["out_wh"][1])
    try:
        import transformers

        transformers_version = transformers.__version__
    except ImportError:
        transformers_version = None
    return {
        "format": META_FORMAT,
        "input": INPUT_FORM,
        "input_shape": [1, 3, out_h, out_w],
        "output": f"float32 [1, {len(heads)}] ordered logits of 'gap >= d_k'; free for d_k when logit_k > threshold",
        "heads_m": heads,
        "camera": str(data.get("camera", "CAM_F0")),
        "frame_wh": [int(v) for v in data["frame_wh"]],
        "crop": [int(v) for v in data["crop"]],
        "out_wh": [out_w, out_h],
        "norm": {"scale": "x / 255", "mean": model["mean"], "std": model["std"], "inside_module": True},
        "resize": _RESIZE,
        "ckpt_sha256": file_sha256(checkpoint),
        "ckpt_epoch": ckpt_meta.get("epoch"),
        "ckpt_val_loss": (ckpt_meta.get("val") or {}).get("loss"),
        "backbone_weights": model.get("weights"),
        "ts_file": os.path.basename(ts_path),
        "ts_sha256": file_sha256(ts_path),
        "ts_bytes": os.path.getsize(ts_path),
        "export": {
            "torch": torch.__version__,
            "transformers": transformers_version,
            "numpy": np.__version__,
            "parity": parity,
        },
    }


def _new_files(out_dir: str, name: str) -> tuple[str, str]:
    """Paths of the module and its meta file; neither may exist yet."""
    paths = (os.path.join(out_dir, name + ".ts"), os.path.join(out_dir, name + ".meta.json"))
    for path in paths:
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; remove it or choose another name or directory")
    return paths


def export_detector(
    checkpoint: str,
    out_dir: str,
    name: str = "near_field_detector",
    weights: str | None = None,
    data_dirs: Sequence[str] = (),
    n_frames: int = 256,
    tol: float = 1e-3,
    backbone: nn.Module | None = None,
) -> dict[str, Any]:
    """Export a training checkpoint to `<name>.ts` and `<name>.meta.json`.

    The traced module must reproduce the network within `tol` on random frames, before and after it is saved and
    loaded again, and, with `data_dirs`, on stored frames, where no frame may change sides at the operating point.

    Args:
        checkpoint: Training checkpoint (`best.pt`).
        out_dir: Output directory.
        name: Base name of the two files.
        weights: SegFormer checkpoint that supplies the encoder architecture (default: the recorded one).
        data_dirs: Data set directories for the check on stored frames.
        n_frames: Number of stored frames compared.
        tol: Largest allowed absolute logit difference.
        backbone: An already built encoder to use instead.

    Returns:
        The meta that was written.

    Raises:
        ExportError: If a check fails; a module that fails after saving is removed.
        FileExistsError: If one of the two files exists; an exported module is never overwritten.
    """
    ts_path, meta_path = _new_files(out_dir, name)
    model, ckpt_meta = load_checkpoint(checkpoint, weights, backbone)
    model = model.float().eval().requires_grad_(False)
    out_w, out_h = (int(v) for v in ckpt_meta["data_cfg"]["out_wh"])
    probes = random_frames((out_h, out_w))
    module = trace_detector(model, probes[2:3])
    parity: dict[str, Any] = {"tol": tol, "random_n": len(probes)}
    parity["random_max_abs"] = check_parity(model, module, probes, tol)
    os.makedirs(out_dir, exist_ok=True)
    module.save(ts_path)
    try:
        loaded = torch.jit.load(ts_path, map_location="cpu").eval()
        parity["reloaded_max_abs"] = check_parity(model, loaded, probes, tol)
        if data_dirs:
            frames = dataset_frames(data_dirs, (out_h, out_w), n_frames)
            parity["frames_max_abs"] = check_parity(model, loaded, frames, tol)
            parity["frames_n"] = check_decisions(model, loaded, frames, ckpt_meta["thresholds_m"])
    except ExportError:
        os.remove(ts_path)
        raise
    meta = build_meta(ckpt_meta, ts_path, checkpoint, parity)
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=1)
        fh.write("\n")
    return meta
