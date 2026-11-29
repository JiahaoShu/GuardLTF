# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

"""Serves GuardLTF to AlpaSim as its egodriver gRPC service: py123d-garage's driver service with the decision layer.

The command line is the one of py123d-garage's evaluate_alpasim, plus an optional `guardltf_config=<file>` naming the
GuardLTF parameters (default: configs/guardltf.yaml of this repository).
"""

from __future__ import annotations

import logging
import signal
import sys
from concurrent import futures
from pathlib import Path

import grpc
import hydra
import torch
from alpasim_grpc.v0 import egodriver_pb2_grpc
from omegaconf import DictConfig
from py123d_garage.common.config_help import CONFIG_PATH, finalize_evaluation, hydra_overrides, register_schema
from py123d_garage.common.logging_setup import setup_logging
from py123d_garage.config.schema.evaluation.alpasim_config import AlpasimBenchmarkConfig
from py123d_garage.evaluation.alpasim.help.config_help import build_policy
from py123d_garage.evaluation.alpasim.help.driver_service import GarageDriver
from py123d_garage.evaluation.alpasim.help.plan import CachedPlan
from py123d_garage.evaluation.alpasim.help.sensor_rig_help import rig_camera_metadatas
from typing_extensions import override

from guardltf.alpasim.mixin import GuardLTFDriverMixin
from guardltf.config import GuardLTFConfig, load_config

LOG = logging.getLogger(__name__)

_CONFIG_ARGUMENT = "guardltf_config="
_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "guardltf.yaml"
_GUARDLTF_CONFIG: list[GuardLTFConfig] = []

register_schema("evaluate_alpasim", AlpasimBenchmarkConfig)


class GuardLTFDriver(GuardLTFDriverMixin, GarageDriver):
    """Serves the plans of the frozen LTF planner through the decoder gate and the decision layer."""

    cached_plan_class = CachedPlan

    def __init__(self, config: AlpasimBenchmarkConfig, guardltf_config: GuardLTFConfig) -> None:
        """
        Sets up the decision layer and starts loading the policy in the background.

        Args:
            config: the benchmark config naming the policy, its rig and the serving options.
            guardltf_config: the GuardLTF parameters.
        """
        super().__init__(config, guardltf_config=guardltf_config)

    @override
    def _load_policy(self) -> None:
        """Loads the policy as the base driver does and attaches the decision layer before the policy serves."""
        try:
            policy = build_policy(
                self._py123d_garage_config,
                torch.device(self._py123d_garage_config.device),
            )
            self.attach_policy(policy)
            camera_id_by_alpasim_id = self._policy_cameras(policy)
            rig_metadatas = rig_camera_metadatas(self._sensor_rig_file, set(camera_id_by_alpasim_id.values()))
            with self._lock:
                self._camera_id_by_alpasim_id = camera_id_by_alpasim_id
                self._rig_metadatas = rig_metadatas
                self._py123d_garage_policy = policy
        except BaseException as error:
            with self._lock:
                self._policy_error = error
            LOG.exception("policy load failed")


def _take_guardltf_config(argv: list[str]) -> GuardLTFConfig:
    """
    Removes the GuardLTF argument from the command line, which hydra parses afterwards, and reads the parameters.

    Args:
        argv: the command line, edited in place.

    Returns:
        the GuardLTF parameters.
    """
    path = _DEFAULT_CONFIG
    for argument in [argument for argument in argv[1:] if argument.startswith(_CONFIG_ARGUMENT)]:
        path = Path(argument[len(_CONFIG_ARGUMENT) :])
        argv.remove(argument)
    return load_config(path)


@hydra.main(config_path=str(CONFIG_PATH), config_name="evaluate_alpasim", version_base=None)
def _serve(cfg: DictConfig) -> None:
    """Runs the gRPC service until it is told to stop; the body mirrors py123d-garage's evaluate_alpasim."""
    setup_logging()
    config = finalize_evaluation(cfg, AlpasimBenchmarkConfig, hydra_overrides())
    driver = GuardLTFDriver(config, _GUARDLTF_CONFIG[0])
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=config.max_workers))
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(driver, server)

    bound_port = server.add_insecure_port(f"{config.host}:{config.port}")
    if bound_port == 0:
        raise RuntimeError(f"failed to bind {config.host}:{config.port}")

    def request_stop(signum: int, frame: object) -> None:
        """
        Stops the server on a termination signal.

        Args:
            signum: the received signal.
            frame: the interrupted stack frame, unused.
        """
        del frame
        LOG.info(f"received signal {signum}, stopping")
        server.stop(grace=0.0)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    server.start()
    LOG.info(f"GuardLTF driver listening on {config.host}:{bound_port}")
    server.wait_for_termination()
    driver.close()


def main() -> None:
    """Reads the GuardLTF parameters, then starts the service with the remaining command line."""
    _GUARDLTF_CONFIG.append(_take_guardltf_config(sys.argv))
    _serve()


if __name__ == "__main__":
    main()
