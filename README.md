# calibridge

`calibridge` is an installable Python CLI package for printable calibration boards,
RGB frame capture, and camera extrinsic calibration. Hardware access is limited to
Intel RealSense and Orbbec cameras; pose estimation is hardware-independent via
`calibridge.estimate_pose_for_frame`.

## Install

```bash
python -m pip install .

# Recommended for development
uv sync
uv run calibridge --help

# Optional hardware backends
python -m pip install '.[realsense]'
python -m pip install '.[orbbec]'
uv sync --extra realsense
uv sync --extra orbbec
```

The base package depends on `opencv-contrib-python` because OpenCV's ArUco module
is required. The Orbbec extra installs the v2 SDK distribution (`pyorbbecsdk2`),
which exposes the runtime import module `pyorbbecsdk`.

## CLI overview

```bash
calibridge --help
calibridge board --help
calibridge devices --help
calibridge record --help
calibridge preview --help
calibridge pose --help
calibridge single images --help
calibridge single realtime --help
calibridge multi images --help
calibridge multi realtime --help
```

## Generate a printable board

A4 and B4 are supported, along with other ISO A/B sizes and Letter.

```bash
calibridge board \
  --output boards/charuco-a4.pdf \
  --page A4 \
  --kind charuco \
  --squares-x 7 \
  --squares-y 5 \
  --square-length 0.025 \
  --marker-length 0.018
```

This also writes `boards/charuco-a4.pdf.json`. Print at 100% scale.

## List devices

```bash
calibridge devices
calibridge devices --backend realsense --json
calibridge devices --backend orbbec --json
```

The output includes backend, serial number, name, and available device metadata.

## Record RGB frames

```bash
calibridge record \
  --backend realsense \
  --serial 136622074052 \
  --output-dir captures/cam0 \
  --count 30
```

Only RGB/color frames are recorded. Intrinsics from the hardware stream are saved
to `metadata.json`.

## Realtime pose preview

Preview the current board pose from one or more cameras. Each camera tile draws
the estimated board axes into the image; multiple cameras are shown in one window.

```bash
calibridge preview \
  --camera realsense=136622074052 \
  --camera realsense=348122070046 \
  --board-metadata boards/charuco-a4.pdf.json
```

Press `q` or `Esc` to exit. For headless checks, render a finite number of frames
without opening a window:

```bash
calibridge preview \
  --camera realsense=136622074052 \
  --board-metadata boards/charuco-a4.pdf.json \
  --max-frames 1 \
  --no-window \
  --output-frame preview.png
```

## Estimate pose for one image

```bash
calibridge pose \
  --image captures/cam0/0000.png \
  --intrinsics intrinsics-cam0.json \
  --board-metadata boards/charuco-a4.pdf.json \
  --output pose.json
```

Library use:

```python
import cv2
from calibridge import estimate_pose_for_frame
from calibridge.pose import load_board_spec, load_intrinsics

frame = cv2.imread("frame.png")
board = load_board_spec("boards/charuco-a4.pdf.json")
camera_matrix, dist_coeffs, _ = load_intrinsics("intrinsics.json")
estimate = estimate_pose_for_frame(frame, board, camera_matrix, dist_coeffs)
print(estimate.camera_from_board)
```

`estimate_pose_for_frame` does not import or touch camera hardware. Camera
adapters only provide an image and intrinsics, making future backends easy to add.

## Single-camera extrinsic calibration

From images:

```bash
calibridge single images \
  --images captures/cam0 \
  --intrinsics intrinsics-cam0.json \
  --board-metadata boards/charuco-a4.pdf.json \
  --output calibration-output/cam0.json
```

From realtime hardware frames:

```bash
calibridge single realtime \
  --backend orbbec \
  --serial CL8A123456 \
  --board-metadata boards/charuco-a4.pdf.json \
  --count 30 \
  --output calibration-output/orbbec-cam.json
```

## Multi-camera extrinsic calibration

From synchronized image folders. File stems must match across cameras, for
example `0000.png`, `0001.png` in every folder.

```bash
calibridge multi images \
  --camera cam0=intrinsics-cam0.json=captures/cam0 \
  --camera cam1=intrinsics-cam1.json=captures/cam1 \
  --board-metadata boards/charuco-a4.pdf.json \
  --output calibration-output/multi.json
```

From realtime hardware frames:

```bash
calibridge multi realtime \
  --camera realsense=136622074052 \
  --camera realsense=348122070046 \
  --board-metadata boards/charuco-a4.pdf.json \
  --count 30 \
  --output calibration-output/multi-live.json
```

## Metadata convention

OpenCV pose estimates use:

```text
camera_from_board: X_camera = R * X_board + t
```

Multi-camera output records:

- `pairs`: every averaged pairwise extrinsic, e.g. `cam1_from_cam0` and inverse.
- `cameras`: averaged camera-to-board extrinsics for each camera.
- `observations`: per-frame detections and per-frame pair estimates or errors.

If `--board-to-world` is provided, it is interpreted as `world_from_board`
(board coordinates to world coordinates). Outputs additionally include
`camera_from_world` and `world_from_camera`, supporting the chain:

```text
world -> board -> cameras
```

`--board-to-world` accepts either a JSON file containing `matrix`, `transform`, or
`vector7`, or an inline 16-number matrix / 7-number `tx ty tz qx qy qz qw` vector.

## Archived previous scripts

The previous scripts, generated PDFs, captured sample frames, Pixi files, and
notes were moved to `archive/` as requested.
