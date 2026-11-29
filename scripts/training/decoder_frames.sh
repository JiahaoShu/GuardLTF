#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors
#
# Recorded nuPlan frames for the road-boundary-aware decoder: frame rows and reference output, which every decoder
# is trained on, then training and export of the preliminary decoder (frames only; used in the ablation).
# See docs/training.md. The steps need different environments; run this script step by step:
#
#   scripts/training/decoder_frames.sh index      py123d-garage training environment, CPU
#   scripts/training/decoder_frames.sh labels     AlpaSim environment (base image), CPU
#   scripts/training/decoder_frames.sh reference  py123d-garage training environment, one GPU
#   scripts/training/decoder_frames.sh train      py123d-garage training environment, one GPU (preliminary decoder)
#   scripts/training/decoder_frames.sh export     any environment with torch, CPU (preliminary decoder)
#
# Required:
#   LTF_DIR      directory of the public checkpoint: model_0.pth, config.yaml, sensor_rig_nuplan.yaml
#   CACHE_STORE  name of the frame cache store of the split nuplan_train at 1 s anchors
#   WORK         working directory; the rows, the training output and the exported decoder are written below it
#   MAP_CACHE    (labels) root of the trajdata map cache of AlpaSim, the directory that contains nuplan_test/maps
# Optional:
#   WORKERS      CPU worker processes (default 12)
#   FORBIDDEN    (index) file with log names that must not occur in the training frames
set -euo pipefail

STEP=${1:?step: index | labels | reference | train | export}
: "${LTF_DIR:?}" "${CACHE_STORE:?}" "${WORK:?}"
WORKERS=${WORKERS:-12}
HERE=$(cd "$(dirname "$0")" && pwd)
PLANNER=(--checkpoint "$LTF_DIR/model_0.pth" --sensor-rig "$LTF_DIR/sensor_rig_nuplan.yaml")

case "$STEP" in
index)
    python "$HERE/decoder.py" index-frames "${PLANNER[@]}" --work-dir "$WORK/tmp" --cache-store "$CACHE_STORE" \
        --out "$WORK/frame_index.npz" --workers "$WORKERS" ${FORBIDDEN:+--forbidden-logs "$FORBIDDEN"}
    ;;
labels)
    python "$HERE/decoder.py" label-frames --index "$WORK/frame_index.npz" --out "$WORK/frames" \
        --map-cache "${MAP_CACHE:?}" --workers "$WORKERS"
    ;;
reference)
    python "$HERE/decoder.py" reference "${PLANNER[@]}" --work-dir "$WORK/tmp" --rows "$WORK/frames" \
        --cache-store "$CACHE_STORE" --workers "$WORKERS"
    ;;
train)
    python "$HERE/decoder.py" train --run preliminary "${PLANNER[@]}" --cache-store "$CACHE_STORE" \
        --frames "$WORK/frames" --out "$WORK/preliminary" --workers "$WORKERS"
    ;;
export)
    python "$HERE/decoder.py" export --run preliminary --public "$LTF_DIR/model_0.pth" \
        --weights-dir "$WORK/preliminary" --out "$WORK/decoder_preliminary/model_0.pth"
    ;;
*)
    echo "unknown step $STEP" >&2
    exit 2
    ;;
esac
