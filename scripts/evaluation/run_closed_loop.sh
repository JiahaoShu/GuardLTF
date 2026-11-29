#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The GuardLTF Authors
#
# Run a scene list through AlpaSim (nuPlan track of the E2E challenge) against a driver that is already running.
#
#   ALPASIM_DIR=/path/to/alpasim ALPASIM_NUPLAN_ROOT=/path/to/nuplan-track-data \
#       scripts/evaluation/run_closed_loop.sh splits/validation.txt runs/guardltf-validation
#
# The list is cut into parts of SCENES_PER_RUN scenes. Each part is one call of the AlpaSim wizard with the
# challenge's nuPlan configuration (+e2e_challenge_nuplan=dev, one rollout per scene) and writes
# <output>/partNNN/aggregate/results-summary.json. A part that already has this file is skipped, so an interrupted
# run can be resumed with the same command. Read the results with
# `python -m guardltf.evaluation.report --runs <output> --scenes <scene list>`.
#
# Required:
#   ALPASIM_DIR          AlpaSim checkout; the wizard is started there with `uv run alpasim_wizard`
#   ALPASIM_NUPLAN_ROOT  data of the nuPlan track (the directory that contains navtest/ and nuplan_test/)
# Optional:
#   DRIVER_HOST          host of the driver                                              (default localhost)
#   DRIVER_PORTS         port of the driver; with several stacks one port per stack, or one port
#                        if the stacks share a driver                                    (default 6789)
#   STACKS               simulator stacks run in parallel                                (default 1)
#   GPUS                 GPU index of the renderer of each stack, separated by spaces    (default "0")
#   SCENES_PER_RUN       scenes per wizard call                                          (default 200)
#   BASE_PORT            first service port of stack 0; stack k uses BASE_PORT + 100 k   (default 6000)
#   CAMERA_CONFIG_DIR    directory with a Hydra group cameras/ (for example the AlpaSim configs of
#                        py123d-garage); if set, the camera preset CAMERAS is used       (default: all 8 cameras)
#   CAMERAS              camera preset in CAMERA_CONFIG_DIR                              (default nuplan_1cam)
#   WIZARD_ARGS          further wizard overrides, separated by spaces
#   DRY_RUN              1 = write the scene lists of the parts and print the wizard calls, run nothing
set -euo pipefail

usage() {   # print the comment block above
    awk 'NR >= 5 && /^#/ { sub(/^# ?/, ""); print; next } NR >= 5 { exit }' "$0"
    exit 2
}

[ $# -eq 2 ] || usage
SCENE_LIST=$1
OUTPUT_DIR=$2
: "${ALPASIM_DIR:?set ALPASIM_DIR to the AlpaSim checkout}"
: "${ALPASIM_NUPLAN_ROOT:?set ALPASIM_NUPLAN_ROOT to the data of the nuPlan track}"
ALPASIM_DIR=$(realpath "$ALPASIM_DIR")
ALPASIM_NUPLAN_ROOT=$(realpath "$ALPASIM_NUPLAN_ROOT")
DRIVER_HOST=${DRIVER_HOST:-localhost}
read -r -a DRIVER_PORT_LIST <<< "${DRIVER_PORTS:-6789}"
STACKS=${STACKS:-1}
read -r -a GPU_LIST <<< "${GPUS:-0}"
SCENES_PER_RUN=${SCENES_PER_RUN:-200}
BASE_PORT=${BASE_PORT:-6000}
CAMERAS=${CAMERAS:-nuplan_1cam}
read -r -a EXTRA_ARGS <<< "${WIZARD_ARGS:-}"
DRY_RUN=${DRY_RUN:-0}

[ -f "$SCENE_LIST" ] || { echo "no scene list $SCENE_LIST" >&2; exit 1; }
[ "$STACKS" -ge 1 ] && [ "$SCENES_PER_RUN" -ge 1 ] || { echo "STACKS and SCENES_PER_RUN must be positive" >&2; exit 1; }
[ "${#GPU_LIST[@]}" -ge "$STACKS" ] || { echo "GPUS must name one GPU per stack ($STACKS)" >&2; exit 1; }
if [ "${#DRIVER_PORT_LIST[@]}" -ne 1 ] && [ "${#DRIVER_PORT_LIST[@]}" -lt "$STACKS" ]; then
    echo "DRIVER_PORTS must name one port, or one port per stack ($STACKS)" >&2
    exit 1
fi
if [ -n "${CAMERA_CONFIG_DIR:-}" ]; then
    EXTRA_ARGS+=("hydra.searchpath=['file://$(realpath "$CAMERA_CONFIG_DIR")']" "+cameras=$CAMERAS")
fi

mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(realpath "$OUTPUT_DIR")

# The scene ids, without blank lines and comments, cut into parts.
awk 'NF && $1 !~ /^#/ { print $1 }' "$SCENE_LIST" > "$OUTPUT_DIR/scenes.txt"
N_SCENES=$(wc -l < "$OUTPUT_DIR/scenes.txt")
[ "$N_SCENES" -gt 0 ] || { echo "the scene list is empty" >&2; exit 1; }
N_PARTS=$(( (N_SCENES + SCENES_PER_RUN - 1) / SCENES_PER_RUN ))
echo "$N_SCENES scenes in $N_PARTS parts of up to $SCENES_PER_RUN, $STACKS stack(s), output $OUTPUT_DIR"

# run_part <part index> <stack index>: one wizard call for the scenes of one part.
run_part() {
    local part=$1 stack=$2
    local part_dir first driver_port ids
    part_dir=$(printf '%s/part%03d' "$OUTPUT_DIR" "$part")
    mkdir -p "$part_dir"
    first=$(( part * SCENES_PER_RUN + 1 ))
    sed -n "${first},$(( first + SCENES_PER_RUN - 1 ))p" "$OUTPUT_DIR/scenes.txt" > "$part_dir/scenes.new"
    if [ -f "$part_dir/scenes.txt" ] && ! cmp -s "$part_dir/scenes.txt" "$part_dir/scenes.new"; then
        rm -f "$part_dir/scenes.new"
        echo "part $part: $part_dir holds other scenes (another list or SCENES_PER_RUN); use a new output directory" >&2
        return 1
    fi
    mv "$part_dir/scenes.new" "$part_dir/scenes.txt"
    if [ -f "$part_dir/aggregate/results-summary.json" ]; then
        echo "part $part: results exist, skipped"
        return 0
    fi
    ids=$(paste -sd, "$part_dir/scenes.txt")
    driver_port=${DRIVER_PORT_LIST[0]}
    [ "${#DRIVER_PORT_LIST[@]}" -gt 1 ] && driver_port=${DRIVER_PORT_LIST[$stack]}
    local command=(
        uv run alpasim_wizard +e2e_challenge_nuplan=dev
        "scenes.scene_ids=[$ids]" scenes.limit_to_first_n=0
        "wizard.log_dir=$part_dir" "wizard.baseport=$(( BASE_PORT + 100 * stack ))"
        "services.renderer.gpus=[${GPU_LIST[$stack]}]"
        "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
    )
    if [ "$DRY_RUN" = 1 ]; then
        echo "part $part (stack $stack, driver $DRIVER_HOST:$driver_port, $(wc -l < "$part_dir/scenes.txt") scenes):"
        echo "  cd $ALPASIM_DIR && ${command[*]:0:4} 'scenes.scene_ids=[...]' ${command[*]:5}"
        return 0
    fi
    echo "part $part: start on stack $stack ($(wc -l < "$part_dir/scenes.txt") scenes)"
    ( cd "$ALPASIM_DIR" && ALPASIM_DRIVER_HOST=$DRIVER_HOST ALPASIM_DRIVER_PORT=$driver_port \
        ALPASIM_NUPLAN_ROOT=$ALPASIM_NUPLAN_ROOT "${command[@]}" ) > "$part_dir/wizard.log" 2>&1 \
        || { echo "part $part: the wizard failed, see $part_dir/wizard.log" >&2; return 1; }
    [ -f "$part_dir/aggregate/results-summary.json" ] \
        || { echo "part $part: no results-summary.json, see $part_dir/wizard.log" >&2; return 1; }
    echo "part $part: done"
}

# Run the parts in waves of STACKS; part p of a wave runs on stack p mod STACKS.
FAILED=0
for (( wave = 0; wave < N_PARTS; wave += STACKS )); do
    PIDS=()
    for (( stack = 0; stack < STACKS && wave + stack < N_PARTS; stack++ )); do
        run_part $(( wave + stack )) "$stack" &
        PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do
        wait "$pid" || FAILED=$(( FAILED + 1 ))
    done
done

if [ "$FAILED" -gt 0 ]; then
    echo "$FAILED part(s) failed; run the same command again to repeat them" >&2
    exit 1
fi
if [ "$DRY_RUN" != 1 ]; then
    echo "all parts done: python -m guardltf.evaluation.report --runs $OUTPUT_DIR --scenes $SCENE_LIST"
fi
