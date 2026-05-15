#!/usr/bin/env bash
set -euo pipefail

SERIAL="${1:-CHANGE_ME_REALSENSE_SERIAL}"

uv run calibridge record \
  --backend realsense \
  --serial "${SERIAL}" \
  --output-dir examples/out/realsense-${SERIAL} \
  --width 1280 \
  --height 720 \
  --fps 30 \
  --count 30
