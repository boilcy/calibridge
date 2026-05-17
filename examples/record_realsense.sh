#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-examples/out/realsense}"
WIDTH="${WIDTH:-1280}"
HEIGHT="${HEIGHT:-720}"
FPS="${FPS:-30}"
COUNT="${COUNT:-30}"
INTERVAL="${INTERVAL:-0}"
TIMEOUT_MS="${TIMEOUT_MS:-5000}"
WARMUP="${WARMUP:-15}"

usage() {
  cat >&2 <<'EOF'
usage: examples/record_realsense.sh SERIAL [SERIAL ...]

Records all listed RealSense cameras at the same time. Each camera writes to:
  ${OUTPUT_DIR}/${SERIAL}

Environment overrides:
  OUTPUT_DIR  default: examples/out/realsense
  WIDTH       default: 1280
  HEIGHT      default: 720
  FPS         default: 30
  COUNT       default: 30
  INTERVAL    default: 0
  TIMEOUT_MS  default: 5000
  WARMUP      default: 15
EOF
}

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  usage
  exit 0
fi

if [ "$#" -lt 1 ]; then
  usage
  exit 2
fi

pids=()

for serial in "$@"; do
  camera_output_dir="${OUTPUT_DIR}/${serial}"
  mkdir -p "${camera_output_dir}"
  printf 'recording RealSense %s -> %s\n' "${serial}" "${camera_output_dir}"
  uv run calibridge record \
    --backend realsense \
    --serial "${serial}" \
    --output-dir "${camera_output_dir}" \
    --width "${WIDTH}" \
    --height "${HEIGHT}" \
    --fps "${FPS}" \
    --count "${COUNT}" \
    --interval "${INTERVAL}" \
    --timeout-ms "${TIMEOUT_MS}" \
    --warmup "${WARMUP}" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

exit "${status}"
