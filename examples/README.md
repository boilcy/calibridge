# calibridge examples

Run examples from the repository root after installing with uv:

```bash
uv sync
```

Examples:

- `generate_board.sh`: create an A4 ChArUco board and metadata sidecar.
- `estimate_pose.py`: call `estimate_pose_for_frame` from Python code.
- `record_realsense.sh`: record RGB frames from one RealSense camera.
- `preview_realsense.sh`: preview one or more RealSense cameras in a single window.
- `multi_from_images.sh`: compute multi-camera extrinsics from synchronized image folders.

The shell examples expect real camera serials or existing image/intrinsics files;
edit the variables at the top of each script before running.
