#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors
#
# Closed-loop rollouts for the road-boundary-aware decoder: rollout rows, reference output, training, export.
# See docs/training.md. The script is run twice with the same commands:
#
#   RUN=intermediate  on the rollouts of the first iteration (GuardLTF (safeguards) drives); its decoder drives the second
#   RUN=final         on the rollouts of both iterations: the final decoder, the decoder of GuardLTF
#
#   scripts/training/decoder_rollouts.sh record     py123d-garage driver environment (with alpasim_grpc), one GPU
#   scripts/training/decoder_rollouts.sh labels     AlpaSim environment (base image), CPU
#   scripts/training/decoder_rollouts.sh reference  py123d-garage training environment, one GPU
#   scripts/training/decoder_rollouts.sh train      py123d-garage training environment, one GPU
#   scripts/training/decoder_rollouts.sh export     any environment with torch, CPU
#
# Required:
#   RUN          intermediate | final
#   LTF_DIR      directory of the public checkpoint: model_0.pth, config.yaml, sensor_rig_nuplan.yaml
#   CACHE_STORE  name of the frame cache store used by decoder_frames.sh
#   WORK         working directory of decoder_frames.sh (it holds frames/ with the reference output)
#   ROLLOUT_RUNS (record, labels) output directories of scripts/evaluation/run_closed_loop.sh, separated by spaces
# Optional:
#   WORKERS      CPU worker processes (default 12)
#   WITHHELD     (train) file with the rollout scenes that are never trained; chosen by a seeded rule when unset
set -euo pipefail

STEP=${1:?step: record | labels | reference | train | export}
: "${RUN:?}" "${LTF_DIR:?}" "${CACHE_STORE:?}" "${WORK:?}"
WORKERS=${WORKERS:-12}
HERE=$(cd "$(dirname "$0")" && pwd)
PLANNER=(--checkpoint "$LTF_DIR/model_0.pth" --sensor-rig "$LTF_DIR/sensor_rig_nuplan.yaml")
ROWS=$WORK/rollouts_$RUN
FEATURES=$WORK/rollout_features

case "$STEP" in
record)
    # shellcheck disable=SC2086
    python "$HERE/decoder.py" record-rollouts --runs ${ROLLOUT_RUNS:?} --out "$FEATURES" "${PLANNER[@]}"
    ;;
labels)
    # shellcheck disable=SC2086
    python "$HERE/decoder.py" label-rollouts --runs ${ROLLOUT_RUNS:?} --features "$FEATURES" --out "$ROWS" \
        --workers "$WORKERS"
    ;;
reference)
    python "$HERE/decoder.py" reference "${PLANNER[@]}" --work-dir "$WORK/tmp" --rows "$ROWS" \
        --features "$FEATURES"
    ;;
train)
    python "$HERE/decoder.py" train --run "$RUN" "${PLANNER[@]}" --cache-store "$CACHE_STORE" --frames "$WORK/frames" \
        --rollouts "$ROWS" --features "$FEATURES" --out "$WORK/$RUN" --workers "$WORKERS" \
        ${WITHHELD:+--withheld-scenes "$WITHHELD"}
    ;;
export)
    python "$HERE/decoder.py" export --run "$RUN" --public "$LTF_DIR/model_0.pth" --weights-dir "$WORK/$RUN" \
        --out "$WORK/decoder_$RUN/model_0.pth"
    ;;
*)
    echo "unknown step $STEP" >&2
    exit 2
    ;;
esac
