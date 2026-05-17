# calibridge examples

Run examples from the repository root after installing with uv:

```bash
uv sync
uv sync --extra all  # for live RealSense and Orbbec examples
```

Examples:

- `generate_board.sh`: create an A4 ChArUco board and metadata sidecar.
- `estimate_pose.py`: call `estimate_pose_for_frame` from Python code.
- `record_realsense.sh`: record RGB frames from one or more RealSense cameras.
- `preview_realsense.sh`: preview one or more RealSense cameras in a single window.
- `multi_from_images.sh`: compute multi-camera extrinsics from synchronized image folders.
- `multi_realtime_interactive.py`: interactively capture live multi-camera frames
  with Space/c and write averaged extrinsics.

The hardware examples expect real camera serials or existing image/intrinsics
files; edit the variables at the top of each script before running.

Interactive live multi-camera calibration example:

```bash
uv run examples/multi_realtime_interactive.py \
  --camera realsense=136622074052 \
  --camera orbbec=CL8A123456 \
  --board-metadata examples/out/charuco-a4.pdf.json \
  --count 30 \
  --output examples/out/multi-live-interactive.json
```

Move the printed board through different visible poses. Capture only when every
camera tile shows `POSE OK`; press Space or `c` to accept a frame group, and
press `q` or Esc to quit early.
