#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from calibridge.calibration import (
    expected_camera_pairs,
    missing_pair_names,
    with_world_transforms,
)
from calibridge.cameras import CameraStream, start_camera, stop_all, warmup
from calibridge.errors import CalibridgeError
from calibridge.io import save_json
from calibridge.pose import BoardSpec, estimate_pose_for_frame, load_board_spec
from calibridge.preview import draw_pose_preview, tile_images
from calibridge.transforms import (
    average_transforms,
    invert_transform,
    transform_payload,
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Interactively capture synchronized live frames and compute "
            "multi-camera extrinsics."
        )
    )
    parser.add_argument(
        "--camera",
        action="append",
        required=True,
        help="BACKEND=SERIAL, or SERIAL when --backend is set; repeat for each camera",
    )
    parser.add_argument(
        "--backend",
        choices=["realsense", "orbbec"],
        help="default backend for --camera SERIAL values",
    )
    parser.add_argument(
        "--board-metadata",
        type=Path,
        default=Path("examples/out/charuco-a4.pdf.json"),
        help="JSON metadata emitted by calibridge board",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("examples/out/multi-live-interactive.json")
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument(
        "--count",
        type=positive_int,
        default=10,
        help="number of accepted Space captures",
    )
    parser.add_argument("--axis-length", type=float, default=0.05)
    parser.add_argument("--tile-width", type=int, default=640)
    parser.add_argument("--min-markers", type=int, default=2)
    parser.add_argument("--min-corners", type=int, default=6)
    parser.add_argument("--window-name", default="calibridge interactive multi capture")
    parser.add_argument(
        "--board-to-world", help="optional world_from_board JSON transform"
    )
    return parser.parse_args(argv)


def parse_camera(value: str, default_backend: str | None) -> tuple[str, str]:
    if "=" in value:
        backend, serial = value.split("=", 1)
    elif default_backend is not None:
        backend, serial = default_backend, value
    else:
        raise CalibridgeError(
            "--camera must be BACKEND=SERIAL unless --backend is provided"
        )
    if backend not in {"realsense", "orbbec"}:
        raise CalibridgeError("camera backend must be realsense or orbbec")
    if not serial:
        raise CalibridgeError("camera serial cannot be empty")
    return backend, serial


def draw_footer(image: np.ndarray, text: str) -> None:
    cv2.rectangle(
        image, (0, image.shape[0] - 34), (image.shape[1], image.shape[0]), (0, 0, 0), -1
    )
    cv2.putText(
        image,
        text,
        (10, image.shape[0] - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )


def estimate_current_poses(
    cameras: Sequence[CameraStream],
    board: BoardSpec,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    poses: dict[str, np.ndarray] = {}
    tiles: list[np.ndarray] = []
    for camera in cameras:
        frame = camera.read(args.timeout_ms)
        camera_matrix, dist_coeffs = camera.intrinsics_arrays()
        preview = draw_pose_preview(
            frame,
            label=f"{camera.backend}:{camera.serial}",
            board=board,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            min_markers=args.min_markers,
            min_corners=args.min_corners,
            axis_length=args.axis_length,
        )
        if preview.ok:
            estimate = estimate_pose_for_frame(
                frame,
                board,
                camera_matrix,
                dist_coeffs,
                min_markers=args.min_markers,
                min_corners=args.min_corners,
            )
            poses[camera.serial] = estimate.camera_from_board
        tiles.append(preview.image)
    return poses, tile_images(tiles, args.tile_width)


def append_observation(
    observations: list[dict[str, object]],
    per_camera: dict[str, list[np.ndarray]],
    pair_estimates: dict[tuple[str, str], list[np.ndarray]],
    poses: dict[str, np.ndarray],
) -> None:
    obs: dict[str, object] = {"index": len(observations)}
    for serial, camera_from_board in poses.items():
        per_camera[serial].append(camera_from_board)
        obs.setdefault("camera_from_board", {})[serial] = transform_payload(
            camera_from_board
        )  # type: ignore[index]

    serials = sorted(poses)
    for source in serials:
        for target in serials:
            if source >= target:
                continue
            target_from_source = np.asarray(poses[target]) @ invert_transform(
                np.asarray(poses[source])
            )
            pair_estimates.setdefault((source, target), []).append(target_from_source)
            obs.setdefault("pair_extrinsics", {})[f"{target}_from_{source}"] = (
                transform_payload(target_from_source)
            )  # type: ignore[index]
    observations.append(obs)


def save_result(
    path: Path,
    board: BoardSpec,
    cameras: Sequence[CameraStream],
    observations: list[dict[str, object]],
    per_camera: dict[str, list[np.ndarray]],
    pair_estimates: dict[tuple[str, str], list[np.ndarray]],
    board_to_world: str | None,
) -> None:
    if not pair_estimates:
        raise CalibridgeError(
            "no capture produced valid poses for at least two cameras"
        )

    expected_pairs = expected_camera_pairs([camera.serial for camera in cameras])
    missing_pairs = missing_pair_names(expected_pairs, pair_estimates)
    if missing_pairs:
        raise CalibridgeError(
            "missing valid observations for camera pairs: " + ", ".join(missing_pairs)
        )

    pairs = {}
    for (source, target), transforms in pair_estimates.items():
        target_from_source = average_transforms(transforms)
        pairs[f"{target}_from_{source}"] = transform_payload(target_from_source)
        pairs[f"{source}_from_{target}"] = transform_payload(
            invert_transform(target_from_source)
        )

    camera_payload = {
        camera.serial: {
            "backend": camera.backend,
            "intrinsics": camera.intrinsics,
            **with_world_transforms(
                average_transforms(per_camera[camera.serial]), board_to_world
            ),
        }
        for camera in cameras
    }
    save_json(
        {
            "mode": "multi-camera-realtime-interactive",
            "board": board.__dict__,
            "camera_serials": [camera.serial for camera in cameras],
            "valid_frame_groups": len(observations),
            "cameras": camera_payload,
            "pairs": pairs,
            "observations": observations,
            "opencv_pose_convention": "camera_from_board: X_camera = R * X_board + t; pair target_from_source maps source camera coordinates into target camera coordinates",
        },
        path,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    specs = [parse_camera(value, args.backend) for value in args.camera]
    if len(specs) < 2:
        raise CalibridgeError(
            "interactive multi-camera calibration requires at least two cameras"
        )
    if len({serial for _, serial in specs}) != len(specs):
        raise CalibridgeError("camera serials must be unique")

    board = load_board_spec(args.board_metadata)
    cameras = [
        start_camera(backend, serial, args.width, args.height, args.fps)
        for backend, serial in specs
    ]
    per_camera: dict[str, list[np.ndarray]] = {camera.serial: [] for camera in cameras}
    pair_estimates: dict[tuple[str, str], list[np.ndarray]] = {}
    observations: list[dict[str, object]] = []

    try:
        warmup(cameras, args.warmup, args.timeout_ms)
        while len(observations) < args.count:
            poses, canvas = estimate_current_poses(cameras, board, args)
            ready = len(poses) == len(cameras)
            status = (
                "ready"
                if ready
                else f"need board pose in every camera ({len(poses)}/{len(cameras)})"
            )
            draw_footer(
                canvas,
                f"Space/c: capture {len(observations)}/{args.count} when ready | q/Esc: quit | {status}",
            )
            cv2.imshow(args.window_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in {27, ord("q")}:
                break
            if key in {32, ord("c")} and ready:
                append_observation(observations, per_camera, pair_estimates, poses)
        cv2.destroyWindow(args.window_name)
    finally:
        stop_all(cameras)

    save_result(
        args.output,
        board,
        cameras,
        observations,
        per_camera,
        pair_estimates,
        args.board_to_world,
    )
    print(f"wrote {args.output} with {len(observations)} interactive captures")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CalibridgeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
