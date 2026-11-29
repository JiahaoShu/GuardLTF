# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

# The GuardLTF container: the submission image of py123d-garage (LTF checkpoint, camera rig, environment) plus this
# package, the road-boundary-aware decoder and the near-field detector. See docs/install.md.
ARG BASE_IMAGE=py123d-garage-ltfv6:dev
FROM ${BASE_IMAGE}

COPY guardltf /opt/guardltf/guardltf
COPY configs /opt/guardltf/configs
COPY docker/image.yaml /opt/guardltf/image.yaml
COPY --from=weights road_boundary_decoder.pth near_field_detector.ts near_field_detector.meta.json /opt/checkpoint/guardltf/

ENV PYTHONPATH=/opt/guardltf
ENTRYPOINT ["sh", "-c", "exec python -m guardltf.alpasim.evaluate ${PY123D_GARAGE_CONFIG} guardltf_config=/opt/guardltf/image.yaml host=\"${ALPASIM_DRIVER_HOST:-0.0.0.0}\" port=\"${ALPASIM_DRIVER_PORT:-6789}\" \"$@\"", "sh"]
