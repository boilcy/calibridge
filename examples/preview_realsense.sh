#!/usr/bin/env bash
set -euo pipefail

BOARD_METADATA="${BOARD_METADATA:-examples/out/charuco-a4.pdf.json}"

if [ "$#" -lt 1 ]; then
  echo "usage: $0 SERIAL [SERIAL ...]" >&2
  exit 2
fi

args=()
for serial in "$@"; do
  args+=(--camera "realsense=${serial}")
done

uv run calibridge preview \
  "${args[@]}" \
  --board-metadata "${BOARD_METADATA}" \
  --width 1280 \
  --height 720 \
  --fps 30
