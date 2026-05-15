from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from calibridge.errors import CalibridgeError, fail
from calibridge.io import collect_images, load_image
from calibridge.pose import BoardSpec, estimate_pose_for_frame, load_intrinsics
from calibridge.transforms import average_transforms, invert_transform, parse_transform, transform_payload

Array = np.ndarray


@dataclass(frozen=True)
class ImageCameraInput:
    serial: str
    intrinsics_path: Path
    image_paths: list[Path]


def with_world_transforms(
    camera_from_board: object,
    board_to_world: str | None,
) -> dict[str, object]:
    camera_from_board_m = np.asarray(camera_from_board, dtype=float).reshape(4, 4)
    payload: dict[str, object] = {
        "camera_from_board": transform_payload(camera_from_board_m),
        "board_from_camera": transform_payload(invert_transform(camera_from_board_m)),
    }
    if board_to_world is not None:
        world_from_board = parse_transform(board_to_world)
        board_from_world = invert_transform(world_from_board)
        camera_from_world = np.matmul(camera_from_board_m, board_from_world)
        world_from_camera = np.matmul(world_from_board, invert_transform(camera_from_board_m))
        payload.update(
            {
                "world_from_board": transform_payload(world_from_board),
                "camera_from_world": transform_payload(camera_from_world),
                "world_from_camera": transform_payload(world_from_camera),
            }
        )
    return payload


def single_from_images(
    images: Sequence[Path],
    intrinsics_path: Path,
    board: BoardSpec,
    *,
    min_markers: int,
    min_corners: int,
    board_to_world: str | None,
) -> dict[str, object]:
    camera_matrix, dist_coeffs, intrinsics = load_intrinsics(intrinsics_path)
    observations: list[dict[str, object]] = []
    estimates = []
    for image_path in collect_images(images):
        try:
            estimate = estimate_pose_for_frame(
                load_image(image_path),
                board,
                camera_matrix,
                dist_coeffs,
                min_markers=min_markers,
                min_corners=min_corners,
            )
        except CalibridgeError as exc:
            observations.append({"image": str(image_path), "error": str(exc)})
            continue
        estimates.append(estimate.camera_from_board)
        observations.append({"image": str(image_path), **estimate.to_json()})
    if not estimates:
        fail("no image produced a valid board pose")
    averaged = average_transforms(estimates)
    return {
        "mode": "single-camera-images",
        "intrinsics": intrinsics,
        "board": board.__dict__,
        "valid_observations": len(estimates),
        "camera": with_world_transforms(averaged, board_to_world),
        "observations": observations,
        "opencv_pose_convention": "camera_from_board: X_camera = R * X_board + t",
    }


def parse_image_camera(value: str) -> ImageCameraInput:
    parts = value.split("=", 2)
    if len(parts) != 3:
        fail("--camera must be SERIAL=INTRINSICS_JSON=IMAGE_OR_DIR")
    serial, intrinsics, image_root = parts
    if not serial:
        fail("--camera serial cannot be empty")
    paths = collect_images([Path(image_root)])
    if not paths:
        fail(f"no images found for camera {serial} at {image_root}")
    return ImageCameraInput(serial, Path(intrinsics), paths)


def group_images_by_stem(cameras: Sequence[ImageCameraInput]) -> list[dict[str, Path]]:
    by_camera = [{path.stem: path for path in camera.image_paths} for camera in cameras]
    common = set(by_camera[0])
    for mapping in by_camera[1:]:
        common &= set(mapping)
    return [{camera.serial: mapping[stem] for camera, mapping in zip(cameras, by_camera, strict=True)} for stem in sorted(common)]


def camera_serials(cameras: Sequence[ImageCameraInput]) -> list[str]:
    serials = [camera.serial for camera in cameras]
    if len(serials) != len(set(serials)):
        fail("camera serials must be unique")
    return serials


def expected_camera_pairs(serials: Sequence[str]) -> list[tuple[str, str]]:
    ordered = sorted(serials)
    return [(source, target) for index, source in enumerate(ordered) for target in ordered[index + 1 :]]


def missing_pair_names(
    expected_pairs: Sequence[tuple[str, str]],
    pair_estimates: Mapping[tuple[str, str], Sequence[Array]],
) -> list[str]:
    return [f"{target}_from_{source}" for source, target in expected_pairs if not pair_estimates.get((source, target))]


def multi_from_images(
    cameras: Sequence[ImageCameraInput],
    board: BoardSpec,
    *,
    min_markers: int,
    min_corners: int,
    board_to_world: str | None,
) -> dict[str, object]:
    if len(cameras) < 2:
        fail("multi-camera calibration requires at least two --camera inputs")
    serials = camera_serials(cameras)
    intrinsics = {camera.serial: load_intrinsics(camera.intrinsics_path) for camera in cameras}
    grouped = group_images_by_stem(cameras)
    if not grouped:
        fail("camera image sets have no matching frame stems")

    per_camera: dict[str, list[Array]] = {camera.serial: [] for camera in cameras}
    pair_estimates: dict[tuple[str, str], list[Array]] = {}
    observations: list[dict[str, object]] = []

    for frame_index, frame in enumerate(grouped):
        poses: dict[str, Array] = {}
        obs: dict[str, object] = {"index": frame_index, "images": {serial: str(path) for serial, path in frame.items()}}
        for camera in cameras:
            camera_matrix, dist_coeffs, _ = intrinsics[camera.serial]
            try:
                estimate = estimate_pose_for_frame(
                    load_image(frame[camera.serial]),
                    board,
                    camera_matrix,
                    dist_coeffs,
                    min_markers=min_markers,
                    min_corners=min_corners,
                )
            except CalibridgeError as exc:
                obs.setdefault("errors", {})[camera.serial] = str(exc)  # type: ignore[index]
                continue
            poses[camera.serial] = estimate.camera_from_board
            per_camera[camera.serial].append(estimate.camera_from_board)
        serials = sorted(poses)
        for source in serials:
            for target in serials:
                if source >= target:
                    continue
                target_from_source = np.asarray(poses[target]) @ invert_transform(poses[source])
                pair_estimates.setdefault((source, target), []).append(target_from_source)
                obs.setdefault("pair_extrinsics", {})[f"{target}_from_{source}"] = transform_payload(target_from_source)  # type: ignore[index]
        observations.append(obs)

    missing_cameras = [serial for serial, transforms in per_camera.items() if not transforms]
    if missing_cameras:
        fail("no valid board pose for cameras: " + ", ".join(missing_cameras))
    missing_pairs = missing_pair_names(expected_camera_pairs(serials), pair_estimates)
    if missing_pairs:
        fail("missing valid observations for camera pairs: " + ", ".join(missing_pairs))

    camera_payload = {
        serial: with_world_transforms(average_transforms(transforms), board_to_world)
        for serial, transforms in per_camera.items()
        if transforms
    }
    pairs = {}
    for (source, target), transforms in pair_estimates.items():
        target_from_source = average_transforms(transforms)
        pairs[f"{target}_from_{source}"] = transform_payload(target_from_source)
        pairs[f"{source}_from_{target}"] = transform_payload(invert_transform(target_from_source))

    return {
        "mode": "multi-camera-images",
        "board": board.__dict__,
        "camera_serials": serials,
        "intrinsics": {serial: data for serial, (_, _, data) in intrinsics.items()},
        "valid_frame_groups": len([obs for obs in observations if "pair_extrinsics" in obs]),
        "cameras": camera_payload,
        "pairs": pairs,
        "observations": observations,
        "opencv_pose_convention": "camera_from_board: X_camera = R * X_board + t; pair target_from_source maps source camera coordinates into target camera coordinates",
    }


def realtime_single_payload(
    serial: str,
    intrinsics: Mapping[str, object],
    estimates: Sequence[Array],
    observations: Sequence[dict[str, object]],
    board: BoardSpec,
    board_to_world: str | None,
) -> dict[str, object]:
    averaged = average_transforms(estimates)
    return {
        "mode": "single-camera-realtime",
        "serial": serial,
        "intrinsics": dict(intrinsics),
        "board": board.__dict__,
        "valid_observations": len(estimates),
        "camera": with_world_transforms(averaged, board_to_world),
        "observations": list(observations),
        "opencv_pose_convention": "camera_from_board: X_camera = R * X_board + t",
    }
