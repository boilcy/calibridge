#!/usr/bin/env bash
set -euo pipefail

BOARD_METADATA="examples/out/charuco-a4.pdf.json"
CAM0_INTRINSICS="examples/out/cam0-intrinsics.json"
CAM1_INTRINSICS="examples/out/cam1-intrinsics.json"
CAM0_IMAGES="examples/out/cam0"
CAM1_IMAGES="examples/out/cam1"

uv run calibridge multi images \
  --camera "cam0=${CAM0_INTRINSICS}=${CAM0_IMAGES}" \
  --camera "cam1=${CAM1_INTRINSICS}=${CAM1_IMAGES}" \
  --board-metadata "${BOARD_METADATA}" \
  --output examples/out/multi-extrinsics.json
