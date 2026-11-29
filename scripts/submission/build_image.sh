#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors

# Builds the GuardLTF container on top of the submission image of py123d-garage.
#   BASE_IMAGE   the image built by py123d-garage's scripts/alpasim_submission/build_docker_image.sh with TRACK=nuplan
#                and the public LTF checkpoint (default py123d-garage-ltfv6:dev)
#   WEIGHTS_DIR  directory with road_boundary_decoder.pth, near_field_detector.ts and near_field_detector.meta.json
#                (default checkpoints)
#   TAG          tag of the new image (default dev)
set -euo pipefail

# Go to the root of the repository, so that relative paths work.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

_base_image="${BASE_IMAGE:-py123d-garage-ltfv6:dev}"
_weights_dir="$(realpath "${WEIGHTS_DIR:-checkpoints}")"
_tag="${TAG:-dev}"

for _file in road_boundary_decoder.pth near_field_detector.ts near_field_detector.meta.json; do
	[[ -f "${_weights_dir}/${_file}" ]] || { echo "missing ${_weights_dir}/${_file}" >&2; exit 1; }
done

docker buildx build \
	-f docker/submission.Dockerfile \
	--build-context weights="${_weights_dir}" \
	--build-arg BASE_IMAGE="${_base_image}" \
	-t "guardltf:${_tag}" \
	.
