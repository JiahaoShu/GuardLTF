# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Training code of the road-boundary-aware decoder and of the near-field detector, on synthetic inputs (CPU)."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import struct
import sys
import tempfile
import types
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn

from guardltf.config import DetectorConfig
from guardltf.detector import read_meta
from guardltf.training.decoder import boundary as B
from guardltf.training.decoder import data as D
from guardltf.training.decoder import labels, losses, planner, road_users
from guardltf.training.decoder import train as T
from guardltf.training.detector import dataset as ds
from guardltf.training.detector import labels as lb
from guardltf.training.detector import model as md
from guardltf.training.detector import train as tr

ROAD = [np.array([[-50.0, -3.0], [400.0, -3.0], [400.0, 3.0], [-50.0, 3.0]])]  # a straight road, 6 m wide
HALF_WIDTH = B.EGO_WIDTH_M / 2
TEMPLATE = torch.tensor(B.footprint_template(), dtype=torch.float32)
SMALL = ds.DatasetConfig(frame_wh=(192, 108), crop=(33, 36, 159, 108), out_wh=(56, 32))  # the real geometry / 10
CPU = torch.device("cpu")
DECODER = "py123d_garage.policy.transfuser.network.decoder"


def raises(exception: type[BaseException], function: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
    try:
        function(*args, **kwargs)
    except exception:
        return True
    return False


def straight(batch: int, offset: float = 0.0, step: float = 0.5) -> torch.Tensor:
    plan = torch.zeros((batch, 64, 3))
    plan[:, :, 0], plan[:, :, 1] = torch.arange(1, 65) * step, offset
    return plan


def boxes_beside(gap: float, offset: float = 0.0) -> torch.Tensor:
    """One long box to the right of a straight plan at lateral `offset`, `gap` metres from the footprint."""
    boxes = torch.full((1, 64, 4, 5), float("nan"))
    boxes[0, :, 0] = torch.tensor([20.0, offset - (HALF_WIDTH + gap + 1.0), 0.0, 40.0, 1.0])
    return boxes


def test_boundary_distance_and_footprint_margin() -> None:
    square, hole = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], float), np.array([[1, 1], [3, 1], [3, 3], [1, 3]], float)
    points = np.array([[2.0, 2.0], [1.0, 2.0], [-1.0, 2.0], [5.0, 5.0]])
    assert np.allclose(B.signed_distance(points, [square]), [2.0, 1.0, -1.0, -np.sqrt(2.0)])
    assert np.allclose(B.signed_distance(np.array([[2.0, 2.0], [3.5, 2.0]]), [square, hole]), [-1.0, 0.5])
    rng, window = np.random.default_rng(1), B.RasterWindow(0.2, -4.0, -6.0, 90, 60)
    angles = np.sort(rng.uniform(0, 2 * np.pi, (5, 6)), axis=1)
    rings = [rng.uniform([-3, -5], [13, 5]) + rng.uniform(1, 6) * np.stack([np.cos(a), np.sin(a)], 1) for a in angles]
    exact = np.clip(B.signed_distance(window.centres(), rings), -B.RASTER_CLIP_M, B.RASTER_CLIP_M)
    assert np.allclose(B.signed_distance_raster(rings, window), exact, atol=1e-12)  # the tiled raster is exact
    assert B.encode_raster(np.array([-10.0, -0.30, 0.0126, 0.15, 10.0])).tolist() == [-127, -12, 1, 6, 127]
    raster, distance = B.raster_label(ROAD, (10.0, 0.0, 0.0)), B.signed_distance_raster(ROAD)
    assert B.on_road_at_start(np.stack([raster, B.raster_label(ROAD, (10.0, 8.0, 0.0))])).tolist() == [True, False]
    for offset in (0.0, 0.5, -1.2, 2.0):
        margin, valid = B.footprint_margin(np.array([10.0, offset, 0.0]), distance)
        assert valid and np.isclose(margin, 3.0 - abs(offset) - HALF_WIDTH, atol=1e-9)
    plans = np.zeros((2, 64, 3))
    plans[:, :, 0], plans[1, :, 1], plans[1, :, 2] = np.arange(1, 65) * 0.4, np.linspace(0.0, 2.5, 64), 0.05
    poses = torch.tensor(plans, dtype=torch.float32, requires_grad=True)
    grid = torch.tensor(np.stack([raster, raster])).float() * B.RASTER_STEP_M
    hard, valid = B.plan_margins_torch(poses, grid, TEMPLATE, 0.0, 40)
    expected = B.plan_margins(plans, np.stack([raster, raster]))[:, :40]  # numpy and torch agree
    assert bool(valid.all()) and np.allclose(hard.detach().numpy(), expected, atol=1e-4)
    soft, _ = B.plan_margins_torch(poses, grid, TEMPLATE, 0.02, 40)
    assert bool((soft <= hard + 1e-6).all()) and bool((hard - soft).max() < 0.1)
    soft[1, 39].backward()
    assert poses.grad[1, 39, 1] < 0 and poses.grad[0].abs().sum() == 0  # moving towards the boundary lowers it


def test_boundary_and_road_user_hinges_and_the_loss() -> None:
    weights = losses.time_weights()
    assert weights[:30].tolist() == [1.0] * 30 and weights[30:40].tolist() == [0.5] * 10 and weights.sum() == 35.0
    distance, mask = torch.tensor([[0.05, 0.25, -0.10], [0.00, 0.10, 0.50]]), torch.tensor([[1, 1, 1], [0, 1, 1]]) > 0
    expected = torch.tensor((0.10 + 0.25 * 0.5 + 0.05) / 4.0)  # sum w_k max(0, m - d_k) / sum w_k over the mask
    assert torch.isclose(losses.hinge(distance, 0.15, torch.tensor([[1.0, 1.0, 0.5]]), mask), expected)
    raster, cfg = torch.tensor(B.raster_label(ROAD, (10.0, 0.0, 0.0))[None]), T.LossConfig(boundary_softmin_m=0.0)
    allowed, offset = torch.tensor([True]), 3.0 - HALF_WIDTH - 0.05  # a margin of 0.05 m to the left boundary
    assert losses.boundary_loss(straight(1), straight(1), raster, allowed, TEMPLATE, cfg) == 0
    close = losses.boundary_loss(straight(1, offset), straight(1), raster, allowed, TEMPLATE, cfg)
    assert torch.isclose(close, torch.tensor(0.10), atol=0.013)
    both = losses.boundary_loss(straight(1, offset), straight(1, offset), raster, allowed, TEMPLATE, cfg)
    assert torch.isclose(both, 1.5 * close)  # the plan that is not served counts with weight 0.5
    torch.manual_seed(0)
    output = {"end_state": torch.randn(4, 1, 6), "plan_actions": straight(4, offset)}
    output["plan_on_path"] = straight(4, offset, 0.55)
    target = {"end_state": torch.randn(4, 6), "plan_actions": straight(4), "plan_on_path": straight(4),
              "raster": raster.expand(4, -1, -1), "speed": torch.tensor([3.0, 9.0, 3.0, 9.0]),
              "allowed": torch.tensor([1, 1, 0, 1]) > 0, "active": torch.tensor([1, 0, 0, 1]) > 0}
    users = {"boxes": boxes_beside(0.2, offset).expand(2, -1, -1, -1), "hinge_on": torch.ones((2, 64)) > 0}
    total, parts = losses.decoder_loss(output, target, target, TEMPLATE, T.final().loss, users)
    weighted = 90 * parts["end_state"] + 18 * parts["arc_length"] + 30 * parts["boundary"] + 30 * parts["road_user"]
    assert abs(float(total) - weighted) < 1e-4 and all(value > 0 for value in parts.values())
    points = torch.tensor([[3.0, 0.0], [0.0, 0.0], [3.0, 2.0], [0.0, 0.5]])
    distance = losses.point_box_distance(points, torch.tensor([0.0, 0.0, 0.0, 2.0, 1.0]))
    assert torch.allclose(distance, torch.tensor([1.0, -1.0, 2.0**0.5, -0.5]), atol=1e-6)
    plan, on, one_step = straight(1).requires_grad_(), torch.ones((1, 64)) > 0, torch.zeros((1, 64)) > 0
    assert losses.road_user_hinge(plan, boxes_beside(0.8), on, TEMPLATE, 0.5, 0.0) == 0
    near = losses.road_user_hinge(plan, boxes_beside(0.2), on, TEMPLATE, 0.5, 0.0)
    one_step[0, 3] = True  # every row is normalised by the fixed sum of the time weights, 35
    assert torch.isclose(near, torch.tensor(0.3), atol=1e-5)
    assert torch.isclose(losses.road_user_hinge(plan, boxes_beside(0.2), one_step, TEMPLATE, 0.5, 0.0), near / 35)
    losses.road_user_hinge(plan, boxes_beside(0.2), on, TEMPLATE, 0.5, 0.05).backward()
    assert bool((plan.grad[0, :40, 1] < 0).all()) and plan.grad[0, 40:].abs().sum() == 0  # pushed away, up to 4 s
    t0, times = 10_000_000, 9_000_000 + np.arange(81) * 100_000
    drive = (times, np.stack([5.0 * (times - t0) * 1e-6, np.zeros(81), np.zeros(81)], 1))  # 5 m/s along x
    served = np.full((64, 3), np.nan)
    served[:50] = np.stack([0.5 * np.arange(1, 51), np.zeros(50), np.zeros(50)], 1)
    car = {"id": "car", "t_us": np.array([t0]), "pose": np.array([[20.0, -(HALF_WIDTH + 0.3 + 1.0), 0.0]]),
           "static": True, "half_length": 2.0, "half_width": 1.0}  # a parked car 0.3 m to the right of the plan
    human = (drive[0], drive[1] + [0.0, 1.0, 0.0])
    label = road_users.label_replan(np.zeros(3), 5.0, t0, served, drive, human, [car])
    assert np.isclose(label["margin"][30], 0.3, atol=1e-6) and label["mask"][30] == 0 and label["nearest_id"] == "car"


class StandInDecoder(nn.Module):
    """A flow decoder with a linear velocity field; at zero state it drives 1.75 m left of the lane centre."""

    _num_state_values = 64 * 3 + 64 * 2 + 64 * 3

    def __init__(self) -> None:
        super().__init__()
        flow = SimpleNamespace(num_inference_steps=4, noise_temperature=0.0, num_averaged_samples=1)
        self._config, self._action_config = SimpleNamespace(planning_config=SimpleNamespace(flow_config=flow)), None
        self.context, self.field = nn.Linear(8 + 4, 16), nn.Linear(self._num_state_values + 17, self._num_state_values)
        self.field.weight.data.mul_(0.02)
        self.field.bias.data.mul_(0.02)
        mean = torch.stack([torch.arange(1, 65) * 0.5, torch.full((64,), 1.75), torch.zeros(64)], 1)
        self.register_buffer("pose_mean", mean)
        self.register_buffer("pose_scale", torch.ones(64, 3))
        self.register_buffer("path_mean", torch.zeros(64, 3))
        self.register_buffer("path_scale", torch.ones(64, 3))

    def forward(self, bev, target_points, speed, *unused, fusion_registers=None):  # noqa: ANN001, ANN002, ANN201
        batch = bev.shape[0]
        tokens = torch.tanh(self.context(torch.cat([bev.reshape(batch, -1), fusion_registers.reshape(batch, -1)], 1)))
        return torch.cat([tokens[:, None].float(), speed.reshape(-1, 1, 1).float().expand(-1, 1, 16)], 1)

    def _velocity(self, context: torch.Tensor, state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        return self.field(torch.cat([state[:, 0], context.mean(1), time[:, None]], 1))[:, None]

    def _unpack(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = state[:, 0]
        return flat[:, :192].reshape(-1, 64, 3), flat[:, 192:320].reshape(-1, 64, 2), flat[:, 320:].reshape(-1, 64, 3)


class StandInBackbone(nn.Sequential):
    def forward(self, camera: torch.Tensor, lidar: object = None) -> tuple[torch.Tensor, None, torch.Tensor]:
        features = super().forward(camera / 255.0)
        registers = features.mean((2, 3)).repeat(1, 2).reshape(-1, 2, 2)
        return nn.functional.adaptive_avg_pool2d(features, 2), None, registers


class StandInFrames:
    """A frame cache of drives along the road, in the layout that `data` reads; a quarter of the frames stand."""

    def __init__(self, count: int) -> None:
        self.datasets, self.cumulative_sizes = [self], [count]
        self.scenes = [SimpleNamespace(log_name=f"log{i % 4}", scene_uuid=f"{i:032x}") for i in range(count)]
        self.speed = [(0.5, 5.0, 5.0, 9.0)[i % 4] for i in range(count)]

    def __getitem__(self, i: int) -> SimpleNamespace:
        camera = torch.full((3, 4, 4), i % 7 * 30, dtype=torch.uint8)
        features = SimpleNamespace(camera_feature=camera, velocity=torch.tensor([self.speed[i]]))
        return SimpleNamespace(features=features, navigation=SimpleNamespace(target_points=torch.zeros(3, 2)))


def test_training_moves_only_the_decoder_lowers_the_hinge_and_exports() -> None:
    names = DECODER.split(".")  # stand-ins for the two decoder modules of py123d-garage that `planner` imports
    for depth in range(1, len(names) + 1):
        sys.modules.setdefault(".".join(names[:depth]), types.ModuleType(".".join(names[:depth]))).__path__ = []
    flow, unicycle = types.ModuleType(DECODER + ".flow_planning_decoder"), types.ModuleType(DECODER + ".unicycle")
    flow._split_speed = lambda tokens: (tokens[:, :-1], tokens[:, -1, 0].float())
    flow.place_on_path = lambda waypoints, path: waypoints + 0.01 * path
    unicycle.state_to_actions = lambda actions, speed, config: actions
    unicycle.rollout = lambda a, speed, config: torch.stack(
        [torch.cumsum(speed[:, None] * 0.1 + 0.05 * a[..., 0], 1), 1.75 + torch.cumsum(0.05 * a[..., 1], 1),
         0 * a[..., 0]], -1)
    for module in (flow, unicycle):
        sys.modules[module.__name__] = module
        setattr(sys.modules[DECODER], module.__name__.rsplit(".", 1)[1], module)
    torch.manual_seed(0)
    policy, cache = nn.Module(), StandInFrames(64)
    policy.backbone = StandInBackbone(nn.Conv2d(3, 2, 1), nn.BatchNorm2d(2))  # batch norm: frozen and in eval mode
    policy.planning_decoder = StandInDecoder()
    policy.policy_config = policy.planning_decoder._config
    planner.freeze_all_but_decoder(policy)
    optim = T.OptimConfig(steps=40, learning_rate=2e-3, warmup_steps=5, checkpoint_steps=(20, 40), log_every=1)
    cfg = dataclasses.replace(T.preliminary(), optim=optim)
    before = {name: value.clone() for name, value in policy.state_dict().items()}
    with tempfile.TemporaryDirectory() as tmp:
        index, rows, out = os.path.join(tmp, "index.npz"), os.path.join(tmp, "frames"), os.path.join(tmp, "out")
        keys = [f"{scene.log_name}/{scene.scene_uuid}" for scene in cache.scenes]  # human drives: straight at 5 m/s
        pose = np.stack([np.arange(64) * 3.0, np.zeros(64), np.zeros(64), np.zeros(64)], 1)
        np.savez(index, key=np.asarray(keys), log=np.asarray([key.split("/")[0] for key in keys]), pose=pose,
                 human=straight(64).numpy(), speed=np.asarray(cache.speed, np.float32), dataset_index=np.arange(64),
                 location=np.asarray(["us-ma-boston"] * 64))
        road = SimpleNamespace(city_map=lambda location: location, region=lambda *_: ROAD, clip=lambda area, _: area)
        labels.build_frame_rows(index, rows, road, workers=1, shard_rows=32)
        planner.build_reference(rows, policy, False, cache=cache, workers=0)
        flags = T.prepare_frames(D.RowStore(rows), cfg.loss.boundary_margin_m)
        assert flags.active.sum() == 48 and len(flags.usable) == 64  # the public plan leaves a margin of 0.10 m
        T.train(policy, cache, rows, out, cfg, workers=0)
        log = [json.loads(line) for line in open(os.path.join(out, "train_log.jsonl"))]
        assert [record["step"] for record in log] == list(range(40))
        assert np.mean([r["boundary"] for r in log[-10:]]) < 0.5 * np.mean([r["boundary"] for r in log[:10]])
        changed = {name for name, value in policy.state_dict().items() if not torch.equal(before[name], value)}
        assert changed and all(name.startswith(planner.DECODER_PREFIX) for name in changed)
        public, weights = os.path.join(out, "public.pth"), os.path.join(out, "decoder_step_20.pt")
        torch.save({"state_dict": {"policy." + name: value for name, value in before.items()}}, public)
        T.export_decoder(public, weights, 0.75, os.path.join(tmp, "export", "model.pth"))
        exported = torch.load(os.path.join(tmp, "export", "model.pth"), weights_only=False)["state_dict"]
        trained = torch.load(weights, weights_only=True)
        assert set(trained) == {name for name, _ in policy.named_parameters() if name.startswith("planning_decoder.")}
        for name, value in before.items():  # public + 0.75 (trained - public), only for the trained tensors
            expected = value + 0.75 * (trained[name] - value) if name in trained else value
            assert torch.equal(exported["policy." + name], expected)
        torch.save({"backbone.0.weight": before["backbone.0.weight"]}, weights)
        assert raises(ValueError, T.export_decoder, public, weights, 0.75, os.path.join(tmp, "x.pth"))  # not decoder
    assert all(T.interpolate(before, trained, 1.0)[name] is trained[name] for name in trained)
    assert all(raises(ValueError, T.interpolate, before, trained, factor) for factor in (0.0, 1.5))
    sampler = D.FrameBatchSampler(np.arange(100, 1100), np.arange(100, 130), T.preliminary().batch, 1, seed=20261105)
    first = next(iter(sampler))  # the same rows as in the runs of the report
    assert first[:6] == [862, 1059, 1040, 641, 699, 282] and first[48:52] == [102, 117, 122, 114]


def test_detector_labels_and_decision() -> None:
    def gap(*actors: tuple[float, ...], pose: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> float:
        return lb.gap_ahead(pose, actors, 4.0, 0.0, 1.45)  # bumper 4 m ahead of the rear axle, corridor 2.9 m wide

    assert abs(gap((4.0 + 5.0 + 2.25, 0.0, 0.0, 4.5, 2.0)) - 5.0) < 1e-9  # rear face 5 m ahead of the bumper
    assert math.isinf(gap((10.0, 3.6, 0.0, 4.5, 2.0))) and math.isinf(gap((-6.0, 0.0, 0.0, 4.5, 2.0)))  # beside, behind
    assert gap((4.0, 0.0, 0.0, 4.5, 2.0)) == 0.0 and gap((64.0, 0.0, 0.0, 4.0, 2.0)) == 30.0  # straddling, capped
    yaw = math.radians(30.0)  # a turned box is measured to its nearest corner
    assert abs(gap((14.0, 0.0, yaw, 4.0, 2.0)) - (10.0 - 0.5 * (4.0 * math.cos(yaw) + 2.0 * math.sin(yaw)))) < 1e-9
    pose, ahead = (12.0, -7.0, math.radians(110.0)), 4.0 + 6.0 + 2.25
    actor = (pose[0] + math.cos(pose[2]) * ahead, pose[1] + math.sin(pose[2]) * ahead, pose[2], 4.5, 2.0)
    assert abs(gap(actor, pose=pose) - 6.0) < 1e-9 and math.isinf(gap(actor))  # in the frame of the ego pose
    gaps = np.array([0.0, 1.99, 2.0, 4.99, 5.0, 7.9, 8.0, 14.0, 15.0, 30.0, np.inf])
    assert lb.ordered_targets(gaps).sum(1).tolist() == lb.gap_class(gaps).tolist() == [0, 0, 1, 3, 4, 5, 6, 7, 8, 8, 8]
    classes = np.array([0] * 10 + [1] * 100 + [8] * 890)
    weights = lb.class_weights(classes, 9, max_ratio=30.0)
    assert abs(weights[classes].mean() - 1.0) < 1e-12 and abs(weights[0] / weights[8] - 30.0) < 1e-9  # 89 uncapped
    logits = np.array([[3.4], [3.6], [3.6], [9.0], [9.0], [2.0]]) + (5 - np.arange(8)) * 0.5  # "at least 8 m" is head 5
    speed, gaps = np.array([0.0, 0.2, 0.0, 0.4, 3.0, 0.0]), np.array([3.0, 4.0, np.inf, 12.0, 2.0, 20.0])
    assert tr.reports_free(logits).tolist() == [False, True, True, True, True, False]  # strictly above 3.5
    table = tr.detector_table(logits, gaps, speed)  # standstill frames only: below 0.5 m/s
    assert [table[k] for k in ("near_frames", "near_reported_free", "far_frames", "far_reported_free")] == [2, 1, 3, 2]


def proto(number: int, value: bytes | float | int) -> bytes:
    """One protobuf field: bytes or a message (length-delimited), a float (32 bit) or an int (fixed 64 bit)."""

    def varint(v: int) -> bytes:
        return bytes([v & 0x7F | (0x80 if v >> 7 else 0)]) + (varint(v >> 7) if v >> 7 else b"")

    if isinstance(value, bytes):
        return varint(number << 3 | 2) + varint(len(value)) + value
    if isinstance(value, float):
        return varint(number << 3 | 5) + struct.pack("<f", value)
    return varint(number << 3 | 1) + struct.pack("<Q", value)


class TinyEncoder(nn.Module):
    """A small stand-in for the SegFormer encoder: four convolution stages at strides 4, 8, 16 and 32."""

    def __init__(self) -> None:
        super().__init__()
        self.dims, layers = [8, 16, 32, 64], [(3, 8, 4), (8, 16, 2), (16, 32, 2), (32, 64, 2)]
        self.stages = nn.ModuleList(nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.GELU()) for a, b, s in layers)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [x := stage(x) for stage in self.stages]


def test_detector_from_rollout_log_to_torchscript() -> None:
    def pose(x: float) -> bytes:
        return proto(1, proto(1, x) + proto(2, 0.0)) + proto(2, proto(1, 1.0))

    def step(t_us: int) -> bytes:  # ego box centre 1.461 m ahead of the rear axle; a car stands 5 m ahead of the bumper
        actors = [(b"EGO", 1.461), (b"car", 1.461 + 2.588 + 5.0 + 2.25)]
        return proto(2, proto(1, t_us) + b"".join(proto(2, proto(1, name) + proto(2, pose(x))) for name, x in actors))

    def decode(data: bytes) -> np.ndarray:
        return np.frombuffer(data[3:], np.uint8).reshape(108, 192, 3)

    sizes = [(b"EGO", 5.176, 2.297), (b"car", 4.5, 2.0)]
    boxes = b"".join(proto(1, proto(1, name) + proto(2, proto(1, a) + proto(2, b))) for name, a, b in sizes)
    entries = [proto(1, proto(2, boxes) + proto(6, pose(1.461))), step(0)]
    for k in range(3):  # camera frames rendered every 0.5 s, 17 ms before their simulation step
        image = proto(4, b"RAW" + np.full((108, 192, 3), 20 * k, np.uint8).tobytes()) + proto(5, b"CAM_F0")
        entries += [proto(11, proto(3, proto(2, 500_000 * k) + proto(3, 500_000 * k + 17_000) + image))]
        entries += [step(500_000 * k + 17_000)]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "run", "part0", "rollouts", "log-0123456789abcdef", "r0", "rollout.asl")
        os.makedirs(os.path.dirname(path))
        with open(path, "wb") as fh:
            fh.writelines(struct.pack(">L", len(entry)) + entry for entry in entries)
        rows = ds.frame_labels(lb.read_rollout_log(path), SMALL)
        expected = [(5.0, 0.0, 0), (5.0, 0.0, 500_000), (5.0, 0.0, 1_000_000)]  # at the time a frame was rendered for
        assert [(row["gap_m"], row["ego_speed"], row["t_us"]) for row in rows] == expected
        data, checkpoint, ts_dir = os.path.join(tmp, "data"), os.path.join(tmp, "model.pt"), os.path.join(tmp, "ts")
        rollouts = lb.find_rollouts([os.path.join(tmp, "run")])
        stats = ds.build_dataset(rollouts, data, SMALL, decode=decode, log=lambda line: None)
        index = ds.load_index([data])
        assert stats["frames"] == 3 and index["gap_m"].tolist() == [5.0] * 3 and index["log"].tolist() == ["log"] * 3
        images = ds.load_images(index, np.arange(3))
        assert images.shape == (3, 32, 56, 3) and images[:, 0, 0, 0].tolist() == [0, 20, 40]
        torch.manual_seed(0)
        model = md.GapNet(TinyEncoder())
        logits, down = md.predict(model, images, CPU), float(nn.functional.softplus(torch.tensor(-4.0)))
        assert logits.shape == (3, 8) and np.allclose(logits, -down * np.arange(8.0), atol=1e-6)  # starts undecided
        with torch.no_grad():
            model.fc[-1].weight.normal_(0.0, 0.2)
        md.save_checkpoint(checkpoint, model, {**md.describe(model, "none"), "data_cfg": SMALL.as_dict(), "epoch": 1})
        loaded, meta = md.load_checkpoint(checkpoint, backbone=TinyEncoder())
        assert meta["thresholds_m"] == list(lb.HEAD_DISTANCES_M) and not loaded.training
        assert np.array_equal(md.predict(loaded, images, CPU), md.predict(model, images, CPU))
        exported_meta = md.export_detector(checkpoint, ts_dir, data_dirs=[data], backbone=TinyEncoder())
        module = torch.jit.load(os.path.join(ts_dir, "near_field_detector.ts"), map_location="cpu").eval()
        with torch.inference_mode():  # the exported module takes uint8 [1, 3, H, W]
            exported = torch.cat([module(torch.from_numpy(image).permute(2, 0, 1)[None]) for image in images]).numpy()
        assert np.allclose(exported, md.predict(model, images, CPU), atol=1e-4)
        assert exported_meta["export"]["parity"]["frames_n"] == 3  # checked on the stored frames, ordered outputs
        names = [os.path.join(ts_dir, "near_field_detector" + suffix) for suffix in (".ts", ".meta.json")]
        driver_meta = read_meta(DetectorConfig(model=names[0], meta=names[1]))  # the driver accepts the pair
        assert driver_meta.input_wh == (56, 32) and driver_meta.heads_m == tuple(lb.HEAD_DISTANCES_M)
        assert raises(FileExistsError, md.export_detector, checkpoint, ts_dir, backbone=TinyEncoder())  # no overwrite
