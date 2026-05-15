from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from calibridge.board import PAGE_SIZES_MM, generate_board
from calibridge.calibration import (
    expected_camera_pairs,
    missing_pair_names,
    multi_from_images,
    parse_image_camera,
    realtime_single_payload,
    single_from_images,
    with_world_transforms,
)
from calibridge.cameras import CameraStream, list_devices, start_camera, stop_all, warmup
from calibridge.errors import CalibridgeError
from calibridge.io import load_image, save_json
from calibridge.pose import BoardSpec, estimate_pose_for_frame, load_board_spec, load_intrinsics
from calibridge.preview import draw_pose_preview, tile_images
from calibridge.transforms import average_transforms, invert_transform, transform_payload

SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


def bounded_int(name: str, minimum: int, maximum: int):
    def parse(value: str) -> int:
        try:
            parsed = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{name} must be an integer") from None
        if parsed < minimum or parsed > maximum:
            raise argparse.ArgumentTypeError(f"{name} must be between {minimum} and {maximum}")
        return parsed

    return parse


def bounded_float(name: str, minimum: float, maximum: float):
    def parse(value: str) -> float:
        try:
            parsed = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{name} must be a number") from None
        if not math.isfinite(parsed) or parsed < minimum or parsed > maximum:
            raise argparse.ArgumentTypeError(f"{name} must be between {minimum:g} and {maximum:g}")
        return parsed

    return parse


def safe_filename(value: str) -> str:
    cleaned = SAFE_FILENAME_PATTERN.sub("_", value.strip()).strip("._")
    return cleaned or "camera"


def board_spec_from_args(args: argparse.Namespace) -> BoardSpec:
    return BoardSpec(
        kind=args.kind,
        dictionary=args.dictionary,
        squares_x=args.squares_x,
        squares_y=args.squares_y,
        square_length=args.square_length,
        marker_length=args.marker_length,
        markers_x=args.markers_x,
        markers_y=args.markers_y,
        marker_separation=args.marker_separation,
        marker_id=args.marker_id,
    )


def board_spec_for_pose(args: argparse.Namespace) -> BoardSpec:
    if args.board_metadata:
        return load_board_spec(args.board_metadata)
    return board_spec_from_args(args)


def add_board_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--kind", choices=["charuco", "grid", "marker"], default="charuco")
    parser.add_argument("--dictionary", default="DICT_4X4_50")
    parser.add_argument("--squares-x", type=bounded_int("squares-x", 2, 100), default=7)
    parser.add_argument("--squares-y", type=bounded_int("squares-y", 2, 100), default=5)
    parser.add_argument("--square-length", type=bounded_float("square-length", 1e-6, 1.0), default=0.025, help="ChArUco square length in meters")
    parser.add_argument("--marker-length", type=bounded_float("marker-length", 1e-6, 1.0), default=0.018, help="Marker side length in meters")
    parser.add_argument("--markers-x", type=bounded_int("markers-x", 1, 100), default=5)
    parser.add_argument("--markers-y", type=bounded_int("markers-y", 1, 100), default=7)
    parser.add_argument("--marker-separation", type=bounded_float("marker-separation", 0.0, 1.0), default=0.006, help="Grid marker gap in meters")
    parser.add_argument("--marker-id", type=bounded_int("marker-id", 0, 9999), default=0)


def add_detection_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--min-markers", type=bounded_int("min-markers", 1, 10000), default=1)
    parser.add_argument("--min-corners", type=bounded_int("min-corners", 1, 10000), default=6)
    parser.add_argument("--board-metadata", type=Path, help="JSON metadata emitted by calibridge board")
    add_board_options(parser)


def add_stream_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=["realsense", "orbbec"], required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--width", type=bounded_int("width", 1, 8192), default=1280)
    parser.add_argument("--height", type=bounded_int("height", 1, 8192), default=720)
    parser.add_argument("--fps", type=bounded_int("fps", 1, 240), default=30)
    parser.add_argument("--timeout-ms", type=bounded_int("timeout-ms", 1, 60000), default=5000)
    parser.add_argument("--warmup", type=bounded_int("warmup", 0, 1000), default=15)


def command_board(args: argparse.Namespace) -> int:
    generate_board(
        board_spec_from_args(args),
        args.output,
        page=args.page,
        landscape=args.landscape,
        dpi=args.dpi,
        margin_mm=args.margin_mm,
        scale_to_fit=args.scale_to_fit,
        border_bits=args.border_bits,
        metadata=args.metadata,
    )
    print(f"wrote {args.output} and metadata sidecar")
    return 0


def command_devices(args: argparse.Namespace) -> int:
    backends = ["realsense", "orbbec"] if args.backend == "all" else [args.backend]
    devices = list_devices(backends)
    payload = [device.__dict__ for device in devices]
    if args.json:
        save_json(payload, None)
    elif not devices:
        print("no supported cameras found")
    else:
        for device in devices:
            detail_text = " ".join(f"{k}={v}" for k, v in device.details.items())
            print(f"backend={device.backend} serial={device.serial} name={device.name} {detail_text}".rstrip())
    return 0


def command_record(args: argparse.Namespace) -> int:
    camera = start_camera(args.backend, args.serial, args.width, args.height, args.fps)
    try:
        warmup([camera], args.warmup, args.timeout_ms)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        metadata = {"backend": args.backend, "serial": args.serial, "intrinsics": camera.intrinsics, "frames": []}
        for index in range(args.count):
            frame = camera.read(args.timeout_ms)
            path = args.output_dir / f"{safe_filename(args.serial)}_{index:04d}.png"
            if not cv2.imwrite(str(path), frame):
                raise CalibridgeError(f"failed to write {path}")
            metadata["frames"].append(str(path))
            if args.interval > 0 and index + 1 < args.count:
                time.sleep(args.interval)
        save_json(metadata, args.output_dir / "metadata.json")
    finally:
        camera.stop()
    print(f"recorded {args.count} RGB frames to {args.output_dir}")
    return 0


def command_pose(args: argparse.Namespace) -> int:
    board = board_spec_for_pose(args)
    camera_matrix, dist_coeffs, intrinsics = load_intrinsics(args.intrinsics)
    estimate = estimate_pose_for_frame(
        load_image(args.image),
        board,
        camera_matrix,
        dist_coeffs,
        min_markers=args.min_markers,
        min_corners=args.min_corners,
    )
    data = {
        "image": str(args.image),
        "intrinsics": intrinsics,
        "board": board.__dict__,
        "opencv_pose_convention": "camera_from_board: X_camera = R * X_board + t",
        **estimate.to_json(),
    }
    save_json(data, args.output)
    return 0


def command_single_images(args: argparse.Namespace) -> int:
    data = single_from_images(
        args.images,
        args.intrinsics,
        board_spec_for_pose(args),
        min_markers=args.min_markers,
        min_corners=args.min_corners,
        board_to_world=args.board_to_world,
    )
    save_json(data, args.output)
    return 0


def command_single_realtime(args: argparse.Namespace) -> int:
    board = board_spec_for_pose(args)
    camera = start_camera(args.backend, args.serial, args.width, args.height, args.fps)
    estimates = []
    observations: list[dict[str, object]] = []
    try:
        warmup([camera], args.warmup, args.timeout_ms)
        camera_matrix, dist_coeffs = camera.intrinsics_arrays()
        for index in range(args.count):
            frame = camera.read(args.timeout_ms)
            try:
                estimate = estimate_pose_for_frame(
                    frame,
                    board,
                    camera_matrix,
                    dist_coeffs,
                    min_markers=args.min_markers,
                    min_corners=args.min_corners,
                )
            except CalibridgeError as exc:
                observations.append({"index": index, "error": str(exc)})
                continue
            estimates.append(estimate.camera_from_board)
            observations.append({"index": index, **estimate.to_json()})
            if args.interval > 0 and index + 1 < args.count:
                time.sleep(args.interval)
    finally:
        camera.stop()
    data = realtime_single_payload(args.serial, camera.intrinsics, estimates, observations, board, args.board_to_world)
    save_json(data, args.output)
    return 0


def command_multi_images(args: argparse.Namespace) -> int:
    cameras = [parse_image_camera(value) for value in args.camera]
    data = multi_from_images(
        cameras,
        board_spec_for_pose(args),
        min_markers=args.min_markers,
        min_corners=args.min_corners,
        board_to_world=args.board_to_world,
    )
    save_json(data, args.output)
    return 0


def parse_live_camera(value: str, default_backend: str | None) -> tuple[str, str]:
    if "=" in value:
        backend, serial = value.split("=", 1)
    elif default_backend is not None:
        backend, serial = default_backend, value
    else:
        raise CalibridgeError("--camera must be BACKEND=SERIAL unless --backend is provided")
    if backend not in {"realsense", "orbbec"}:
        raise CalibridgeError("camera backend must be realsense or orbbec")
    if not serial:
        raise CalibridgeError("camera serial cannot be empty")
    return backend, serial


def command_multi_realtime(args: argparse.Namespace) -> int:
    board = board_spec_for_pose(args)
    specs = [parse_live_camera(value, args.backend) for value in args.camera]
    if len(specs) < 2:
        raise CalibridgeError("multi-camera realtime calibration requires at least two cameras")
    if len({serial for _, serial in specs}) != len(specs):
        raise CalibridgeError("camera serials must be unique")
    cameras = [start_camera(backend, serial, args.width, args.height, args.fps) for backend, serial in specs]
    per_camera: dict[str, list[np.ndarray]] = {camera.serial: [] for camera in cameras}
    pair_estimates: dict[tuple[str, str], list[np.ndarray]] = {}
    observations: list[dict[str, object]] = []
    try:
        warmup(cameras, args.warmup, args.timeout_ms)
        for index in range(args.count):
            poses: dict[str, np.ndarray] = {}
            obs: dict[str, object] = {"index": index}
            for camera in cameras:
                frame = camera.read(args.timeout_ms)
                camera_matrix, dist_coeffs = camera.intrinsics_arrays()
                try:
                    estimate = estimate_pose_for_frame(
                        frame,
                        board,
                        camera_matrix,
                        dist_coeffs,
                        min_markers=args.min_markers,
                        min_corners=args.min_corners,
                    )
                except CalibridgeError as exc:
                    obs.setdefault("errors", {})[camera.serial] = str(exc)  # type: ignore[index]
                    continue
                poses[camera.serial] = estimate.camera_from_board
                per_camera[camera.serial].append(estimate.camera_from_board)
                obs.setdefault("camera_from_board", {})[camera.serial] = estimate.to_json()["camera_from_board"]  # type: ignore[index]
            serials = sorted(poses)
            for source in serials:
                for target in serials:
                    if source >= target:
                        continue
                    target_from_source = np.asarray(poses[target]) @ invert_transform(np.asarray(poses[source]))
                    pair_estimates.setdefault((source, target), []).append(target_from_source)
                    obs.setdefault("pair_extrinsics", {})[f"{target}_from_{source}"] = transform_payload(target_from_source)  # type: ignore[index]
            observations.append(obs)
            if args.interval > 0 and index + 1 < args.count:
                time.sleep(args.interval)
    finally:
        stop_all(cameras)

    if not pair_estimates:
        raise CalibridgeError("no realtime frame produced valid poses for at least two cameras")
    missing_cameras = [serial for serial, transforms in per_camera.items() if not transforms]
    if missing_cameras:
        raise CalibridgeError("no valid board pose for cameras: " + ", ".join(missing_cameras))
    missing_pairs = missing_pair_names(expected_camera_pairs([camera.serial for camera in cameras]), pair_estimates)
    if missing_pairs:
        raise CalibridgeError("missing valid observations for camera pairs: " + ", ".join(missing_pairs))
    pairs = {}
    for (source, target), transforms in pair_estimates.items():
        target_from_source = average_transforms(transforms)  # type: ignore[arg-type]
        pairs[f"{target}_from_{source}"] = transform_payload(target_from_source)
        pairs[f"{source}_from_{target}"] = transform_payload(invert_transform(target_from_source))
    camera_payload = {
        camera.serial: {
            "backend": camera.backend,
            "intrinsics": camera.intrinsics,
            **with_world_transforms(average_transforms(transforms), args.board_to_world),
        }
        for camera in cameras
        for transforms in [per_camera[camera.serial]]
        if transforms
    }
    save_json(
        {
            "mode": "multi-camera-realtime",
            "board": board.__dict__,
            "camera_serials": [camera.serial for camera in cameras],
            "valid_frame_groups": len([obs for obs in observations if "pair_extrinsics" in obs]),
            "cameras": camera_payload,
            "pairs": pairs,
            "observations": observations,
            "opencv_pose_convention": "camera_from_board: X_camera = R * X_board + t; pair target_from_source maps source camera coordinates into target camera coordinates",
        },
        args.output,
    )
    return 0


def write_preview_frame(path: Path, image: np.ndarray, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        if not cv2.imwrite(str(path), image):
            raise CalibridgeError(f"failed to write {path}")
        return

    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise CalibridgeError(f"failed to encode {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd: int | None = None
    try:
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "wb") as file:
            fd = None
            file.write(np.asarray(encoded).tobytes())
    except FileExistsError:
        raise CalibridgeError(f"{path} already exists; pass --force-output to overwrite it") from None
    except OSError as exc:
        raise CalibridgeError(f"failed to create {path}: {exc}") from None
    finally:
        if fd is not None:
            os.close(fd)


def command_preview(args: argparse.Namespace) -> int:
    if args.no_window and args.max_frames == 0:
        raise CalibridgeError("--no-window requires --max-frames")
    board = board_spec_for_pose(args)
    specs = [parse_live_camera(value, args.backend) for value in args.camera]
    if len({serial for _, serial in specs}) != len(specs):
        raise CalibridgeError("camera serials must be unique")

    cameras: list[CameraStream] = []
    try:
        for backend, serial in specs:
            cameras.append(start_camera(backend, serial, args.width, args.height, args.fps))
        warmup(cameras, args.warmup, args.timeout_ms)
        frame_index = 0
        last_canvas = None
        while args.max_frames == 0 or frame_index < args.max_frames:
            previews = []
            for camera in cameras:
                frame = camera.read(args.timeout_ms)
                camera_matrix, dist_coeffs = camera.intrinsics_arrays()
                result = draw_pose_preview(
                    frame,
                    label=f"{camera.backend}:{camera.serial}",
                    board=board,
                    camera_matrix=camera_matrix,
                    dist_coeffs=dist_coeffs,
                    min_markers=args.min_markers,
                    min_corners=args.min_corners,
                    axis_length=args.axis_length,
                )
                previews.append(result.image)
            canvas = tile_images(previews, args.tile_width)
            draw_preview_footer(canvas)
            last_canvas = canvas

            if not args.no_window:
                cv2.imshow(args.window_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
            frame_index += 1

        if args.output_frame is not None and last_canvas is not None:
            write_preview_frame(args.output_frame, last_canvas, overwrite=args.force_output)
    finally:
        stop_all(cameras)
        if not args.no_window:
            cv2.destroyAllWindows()
    return 0


def draw_preview_footer(image: np.ndarray) -> None:
    text = "calibridge preview | board axes: X red, Y green, Z blue | press q or Esc to quit"
    cv2.rectangle(image, (0, image.shape[0] - 32), (image.shape[1], image.shape[0]), (0, 0, 0), -1)
    cv2.putText(
        image,
        text,
        (10, image.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="calibridge", description="RGB camera extrinsic calibration CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    board = subparsers.add_parser("board", help="generate a printable calibration board")
    board.add_argument("--output", type=Path, required=True)
    board.add_argument("--page", choices=sorted(PAGE_SIZES_MM), default="A4")
    board.add_argument("--landscape", action="store_true")
    board.add_argument("--dpi", type=bounded_int("dpi", 50, 1200), default=300)
    board.add_argument("--margin-mm", type=bounded_float("margin-mm", 0.0, 200.0), default=10.0)
    board.add_argument("--scale-to-fit", action="store_true")
    board.add_argument("--border-bits", type=bounded_int("border-bits", 1, 10), default=1)
    board.add_argument("--metadata", type=Path)
    add_board_options(board)
    board.set_defaults(func=command_board)

    devices = subparsers.add_parser("devices", help="list RealSense and Orbbec devices")
    devices.add_argument("--backend", choices=["all", "realsense", "orbbec"], default="all")
    devices.add_argument("--json", action="store_true")
    devices.set_defaults(func=command_devices)

    record = subparsers.add_parser("record", help="record RGB frames from one camera")
    add_stream_options(record)
    record.add_argument("--output-dir", type=Path, required=True)
    record.add_argument("--count", type=bounded_int("count", 1, 100000), default=30)
    record.add_argument("--interval", type=bounded_float("interval", 0.0, 86400.0), default=0.0)
    record.set_defaults(func=command_record)

    preview = subparsers.add_parser("preview", help="preview live board pose from one or more cameras")
    preview.add_argument("--camera", action="append", required=True, help="BACKEND=SERIAL, or SERIAL when --backend is set; repeat for each camera")
    preview.add_argument("--backend", choices=["realsense", "orbbec"], help="default backend for --camera SERIAL values")
    preview.add_argument("--width", type=bounded_int("width", 1, 8192), default=1280)
    preview.add_argument("--height", type=bounded_int("height", 1, 8192), default=720)
    preview.add_argument("--fps", type=bounded_int("fps", 1, 240), default=30)
    preview.add_argument("--timeout-ms", type=bounded_int("timeout-ms", 1, 60000), default=5000)
    preview.add_argument("--warmup", type=bounded_int("warmup", 0, 1000), default=15)
    preview.add_argument("--axis-length", type=bounded_float("axis-length", 1e-6, 10.0), default=0.05, help="drawn pose axis length in meters")
    preview.add_argument("--tile-width", type=bounded_int("tile-width", 160, 4096), default=640, help="maximum displayed width per camera tile")
    preview.add_argument("--window-name", default="calibridge preview")
    preview.add_argument("--max-frames", type=bounded_int("max-frames", 0, 100000), default=0, help="0 means run until q/Esc")
    preview.add_argument("--output-frame", type=Path, help="write the last rendered preview frame")
    preview.add_argument("--force-output", action="store_true", help="allow --output-frame to overwrite an existing file")
    preview.add_argument("--no-window", action="store_true", help="render without cv2.imshow; useful for headless checks with --output-frame")
    add_detection_options(preview)
    preview.set_defaults(func=command_preview)

    pose = subparsers.add_parser("pose", help="estimate board pose for one image")
    pose.add_argument("--image", type=Path, required=True)
    pose.add_argument("--intrinsics", type=Path, required=True)
    pose.add_argument("--output", type=Path)
    add_detection_options(pose)
    pose.set_defaults(func=command_pose)

    single = subparsers.add_parser("single", help="single-camera extrinsic calibration")
    single_sub = single.add_subparsers(dest="source", required=True)
    single_images = single_sub.add_parser("images", help="calibrate from images")
    single_images.add_argument("--images", type=Path, nargs="+", required=True)
    single_images.add_argument("--intrinsics", type=Path, required=True)
    single_images.add_argument("--output", type=Path, required=True)
    single_images.add_argument("--board-to-world")
    add_detection_options(single_images)
    single_images.set_defaults(func=command_single_images)

    single_realtime = single_sub.add_parser("realtime", help="calibrate from live camera frames")
    add_stream_options(single_realtime)
    single_realtime.add_argument("--count", type=bounded_int("count", 1, 100000), default=30)
    single_realtime.add_argument("--interval", type=bounded_float("interval", 0.0, 86400.0), default=0.0)
    single_realtime.add_argument("--output", type=Path, required=True)
    single_realtime.add_argument("--board-to-world")
    add_detection_options(single_realtime)
    single_realtime.set_defaults(func=command_single_realtime)

    multi = subparsers.add_parser("multi", help="multi-camera extrinsic calibration")
    multi_sub = multi.add_subparsers(dest="source", required=True)
    multi_images = multi_sub.add_parser("images", help="calibrate from synchronized image sets")
    multi_images.add_argument("--camera", action="append", required=True, help="SERIAL=INTRINSICS_JSON=IMAGE_OR_DIR; image stems must match across cameras")
    multi_images.add_argument("--output", type=Path, required=True)
    multi_images.add_argument("--board-to-world")
    add_detection_options(multi_images)
    multi_images.set_defaults(func=command_multi_images)

    multi_realtime = multi_sub.add_parser("realtime", help="calibrate from live synchronized camera frames")
    multi_realtime.add_argument("--camera", action="append", required=True, help="BACKEND=SERIAL, or SERIAL when --backend is set; repeat for each camera")
    multi_realtime.add_argument("--backend", choices=["realsense", "orbbec"], help="default backend for --camera SERIAL values")
    multi_realtime.add_argument("--width", type=bounded_int("width", 1, 8192), default=1280)
    multi_realtime.add_argument("--height", type=bounded_int("height", 1, 8192), default=720)
    multi_realtime.add_argument("--fps", type=bounded_int("fps", 1, 240), default=30)
    multi_realtime.add_argument("--timeout-ms", type=bounded_int("timeout-ms", 1, 60000), default=5000)
    multi_realtime.add_argument("--warmup", type=bounded_int("warmup", 0, 1000), default=15)
    multi_realtime.add_argument("--count", type=bounded_int("count", 1, 100000), default=30)
    multi_realtime.add_argument("--interval", type=bounded_float("interval", 0.0, 86400.0), default=0.0)
    multi_realtime.add_argument("--output", type=Path, required=True)
    multi_realtime.add_argument("--board-to-world")
    add_detection_options(multi_realtime)
    multi_realtime.set_defaults(func=command_multi_realtime)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except CalibridgeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
