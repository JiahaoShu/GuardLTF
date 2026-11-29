# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""The near-field detector: a small camera network that tells whether the road right ahead of a held car is free."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import math
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from guardltf.config import DetectorConfig

LOG = logging.getLogger(__name__)

_META_FORMAT = "nfd_ts_v1"
_META_INPUT = "uint8_nchw_rgb"
# A frame stamped up to this long after the replan still counts as current.
_CLOCK_TOLERANCE_S = 0.001


@dataclasses.dataclass(frozen=True)
class DetectorMeta:
    """The description exported with the TorchScript module."""

    # The gap in m each ordered output stands for ("gap of at least ...").
    heads_m: tuple[float, ...]
    # The logical id of the camera the detector was trained on.
    camera: str
    frame_wh: tuple[int, int]
    # The crop (u0, v0, u1, v1) of the frame in pixels, ends exclusive.
    crop: tuple[int, int, int, int]
    # The (width, height) the crop is resized to.
    input_wh: tuple[int, int]


def read_meta(cfg: DetectorConfig) -> DetectorMeta:
    """
    Reads the detector's meta file and checks that it belongs to the model file.

    Args:
        cfg: the detector parameters naming the two files.

    Returns:
        the meta.

    Raises:
        ValueError: if the meta is not of the expected format, lacks the free-distance head or names another model.
    """
    with open(cfg.meta, encoding="utf-8") as handle:
        raw = json.load(handle)
    meta = DetectorMeta(
        heads_m=tuple(float(value) for value in raw["heads_m"]),
        camera=str(raw["camera"]),
        frame_wh=tuple(int(value) for value in raw["frame_wh"]),
        crop=tuple(int(value) for value in raw["crop"]),
        input_wh=tuple(int(value) for value in raw["out_wh"]),
    )
    if raw["format"] != _META_FORMAT or raw["input"] != _META_INPUT or cfg.free_distance_m not in meta.heads_m:
        raise ValueError(f"{cfg.meta}: not a {_META_FORMAT} meta with a head for {cfg.free_distance_m:g} m")
    with open(cfg.model, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    if str(raw["ts_sha256"]).lower() != digest:
        raise ValueError(f"{cfg.meta} does not describe {cfg.model} (sha256 differs)")
    return meta


def decode_image(image_bytes: bytes) -> np.ndarray:
    """
    Decodes an encoded camera frame as the detector's training frames were decoded.

    Args:
        image_bytes: the encoded frame.

    Returns:
        the RGB image (height, width, 3) as uint8.
    """
    try:
        from PIL import Image
    except ImportError:
        import cv2

        bgr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"{len(image_bytes)} bytes decode to no image") from None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.asarray(Image.open(io.BytesIO(image_bytes)).convert("RGB"))


def preprocess(frame_rgb: np.ndarray, meta: DetectorMeta) -> Any:
    """
    Crops and resizes a frame to the detector's input.

    Args:
        frame_rgb: the RGB frame (height, width, 3) as uint8, of the size the meta names.
        meta: the detector's meta.

    Returns:
        the uint8 tensor (1, 3, height, width); scaling and normalisation live inside the module.
    """
    import torch

    frame = np.asarray(frame_rgb)
    expected = (int(meta.frame_wh[1]), int(meta.frame_wh[0]), 3)
    if frame.ndim != 3 or frame.shape != expected or frame.dtype != np.uint8:
        raise ValueError(f"frame {frame.shape} {frame.dtype}, expected {expected} uint8")
    u0, v0, u1, v1 = meta.crop
    width, height = meta.input_wh
    tensor = torch.from_numpy(np.ascontiguousarray(frame[None, v0:v1, u0:u1])).permute(0, 3, 1, 2).float()
    if (tensor.shape[2], tensor.shape[3]) != (height, width):
        tensor = torch.nn.functional.interpolate(
            tensor,
            size=(height, width),
            mode="bilinear",
            antialias=True,
            align_corners=False,
        )
    return tensor.round_().clamp_(0, 255).to(torch.uint8)


class NearFieldDetector:
    """Keeps the newest front-camera frame of every scene and judges it when the standstill module asks."""

    def __init__(self, cfg: DetectorConfig, decode: Callable[[bytes], np.ndarray] = decode_image) -> None:
        """
        Reads the meta; the model itself is loaded with the policy.

        Args:
            cfg: the detector parameters.
            decode: the decoder of the camera frames.
        """
        self._cfg = cfg
        self._decode = decode
        self._meta = read_meta(cfg)
        self._head = self._meta.heads_m.index(cfg.free_distance_m)
        self._model: Any = None
        self._device: Any = None
        self._frames: dict[str, tuple[int, bytes]] = {}
        self._lock = threading.Lock()

    def load(self, device: Any) -> None:
        """
        Loads and warms up the model; a failure leaves the detector without a model, which never reports a free road.

        Args:
            device: the device of the policy.
        """
        try:
            import torch

            model = torch.jit.load(self._cfg.model, map_location=device).eval()
            width, height = self._meta.input_wh
            frame = torch.zeros((1, 3, height, width), dtype=torch.uint8, device=device)
            with torch.inference_mode():
                for _ in range(3):
                    logits = model(frame)
            if tuple(logits.shape) != (1, len(self._meta.heads_m)) or not bool(torch.isfinite(logits).all()):
                raise ValueError(f"warm-up output of shape {tuple(logits.shape)}")
            self._model, self._device = model, device
        except Exception as error:
            LOG.warning(f"near-field detector not loaded, basic creep only: {type(error).__name__}: {error}")

    def keep_frame(self, session_uuid: str, logical_id: Any, frame_end_us: int, image_bytes: bytes) -> None:
        """
        Keeps a frame of the detector's camera when it is the scene's newest.

        Args:
            session_uuid: the scene's id.
            logical_id: the logical id of the camera the frame comes from.
            frame_end_us: the time the frame was taken.
            image_bytes: the encoded frame.
        """
        if not (str(logical_id) == self._meta.camera or str(logical_id).endswith(self._meta.camera)):
            return
        with self._lock:
            newest = self._frames.get(session_uuid)
            if newest is None or int(frame_end_us) >= newest[0]:
                self._frames[session_uuid] = (int(frame_end_us), image_bytes)

    def forget(self, session_uuid: str) -> None:
        """Drops the frame of a closed scene."""
        with self._lock:
            self._frames.pop(session_uuid, None)

    def road_is_free(self, session_uuid: str, time_us: int, inference_lock: Any) -> bool:
        """
        Judges the scene's newest frame.

        Args:
            session_uuid: the scene's id.
            time_us: the time of the replan.
            inference_lock: the lock that serialises the forwards on the device.

        Returns:
            True when the logit of the free-distance head exceeds the threshold; False without a model, without a
            current frame and for a logit that is not a number.
        """
        import torch

        with self._lock:
            frame = self._frames.get(session_uuid)
        if self._model is None or frame is None:
            return False
        age_s = (int(time_us) - frame[0]) / 1e6
        if not -_CLOCK_TOLERANCE_S <= age_s <= self._cfg.max_frame_age_s:
            return False
        tensor = preprocess(self._decode(frame[1]), self._meta)
        with inference_lock, torch.inference_mode():
            logits = self._model(tensor.to(self._device)).float().cpu()
        logit = float(logits[0, self._head])
        return math.isfinite(logit) and logit > self._cfg.logit_threshold
