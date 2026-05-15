#!/usr/bin/env bash
set -euo pipefail

mkdir -p examples/out

uv run calibridge board \
  --output examples/out/charuco-a4.pdf \
  --page A4 \
  --kind charuco \
  --squares-x 7 \
  --squares-y 5 \
  --square-length 0.025 \
  --marker-length 0.018

echo "Wrote examples/out/charuco-a4.pdf and examples/out/charuco-a4.pdf.json"
