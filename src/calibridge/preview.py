from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence, cast

import cv2
import numpy as np

from calibridge.errors import CalibridgeError, fail
from calibridge.pose import BoardSpec, estimate_pose_for_frame
from calibridge.transforms import matrix_to_vector7


@dataclass(frozen=True)
class PreviewResult:
    image: np.ndarray
    ok: bool
    message: str


def draw_pose_preview(
    frame: np.ndarray,
    *,
    label: str,
    board: BoardSpec,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    min_markers: int,
    min_corners: int,
    axis_length: float,
) -> PreviewResult:
    image = np.asarray(frame).copy()
    try:
        estimate = estimate_pose_for_frame(
            image,
            board,
            camera_matrix,
            dist_coeffs,
            min_markers=min_markers,
            min_corners=min_corners,
        )
    except CalibridgeError as exc:
        draw_status(image, label, False, str(exc))
        return PreviewResult(image, False, str(exc))

    cv2.drawFrameAxes(
        cast(Any, image),
        cast(Any, camera_matrix),
        cast(Any, dist_coeffs),
        cast(Any, estimate.rvec.reshape(3, 1)),
        cast(Any, estimate.tvec.reshape(3, 1)),
        axis_length,
    )
    tx, ty, tz, qx, qy, qz, qw = matrix_to_vector7(estimate.camera_from_board)
    message = (
        f"t=({tx:+.3f},{ty:+.3f},{tz:+.3f})m "
        f"q=({qx:+.2f},{qy:+.2f},{qz:+.2f},{qw:+.2f})"
    )
    draw_status(image, label, True, message)
    return PreviewResult(image, True, message)


def draw_status(image: np.ndarray, label: str, ok: bool, message: str) -> None:
    color = (50, 220, 50) if ok else (40, 40, 240)
    draw_text_box(image, 10, 28, label, color)
    draw_text_box(image, 10, 60, "POSE OK" if ok else "NO POSE", color)
    draw_text_box(image, 10, 92, message[:120], color)


def draw_text_box(
    image: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    thickness = 2
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    top = max(0, y - height - baseline - 6)
    bottom = min(image.shape[0] - 1, y + baseline + 4)
    right = min(image.shape[1] - 1, x + width + 10)
    overlay = image.copy()
    cv2.rectangle(overlay, (x - 4, top), (right, bottom), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0.0, image)
    cv2.putText(image, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def tile_images(images: Sequence[np.ndarray], max_tile_width: int = 640) -> np.ndarray:
    if not images:
        fail("no images to preview")

    resized = [resize_for_tile(image, max_tile_width) for image in images]
    cols = math.ceil(math.sqrt(len(resized)))
    rows = math.ceil(len(resized) / cols)
    tile_h = max(image.shape[0] for image in resized)
    tile_w = max(image.shape[1] for image in resized)
    canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)

    for index, image in enumerate(resized):
        row = index // cols
        col = index % cols
        y = row * tile_h
        x = col * tile_w
        canvas[y : y + image.shape[0], x : x + image.shape[1]] = image
    return canvas


def resize_for_tile(image: np.ndarray, max_tile_width: int) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(cast(Any, image), cv2.COLOR_GRAY2BGR)
    if image.shape[1] <= max_tile_width:
        return image
    scale = max_tile_width / image.shape[1]
    height = max(1, int(round(image.shape[0] * scale)))
    return cv2.resize(cast(Any, image), (max_tile_width, height), interpolation=cv2.INTER_AREA)
