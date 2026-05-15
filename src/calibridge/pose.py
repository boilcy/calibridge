from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from calibridge.errors import fail
from calibridge.transforms import make_transform, transform_payload

Array = NDArray[np.generic]


@dataclass(frozen=True)
class BoardSpec:
    kind: str = "charuco"
    dictionary: str = "DICT_4X4_50"
    squares_x: int = 7
    squares_y: int = 5
    square_length: float = 0.025
    marker_length: float = 0.018
    markers_x: int = 5
    markers_y: int = 7
    marker_separation: float = 0.006
    marker_id: int = 0

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "BoardSpec":
        merged = asdict(cls())
        board_data = data.get("board")
        if isinstance(board_data, Mapping):
            merged.update(board_data)
        merged.update({key: value for key, value in data.items() if key in merged})
        return cls(
            kind=str(merged["kind"]),
            dictionary=str(merged["dictionary"]),
            squares_x=int(merged["squares_x"]),
            squares_y=int(merged["squares_y"]),
            square_length=float(merged["square_length"]),
            marker_length=float(merged["marker_length"]),
            markers_x=int(merged["markers_x"]),
            markers_y=int(merged["markers_y"]),
            marker_separation=float(merged["marker_separation"]),
            marker_id=int(merged["marker_id"]),
        )


@dataclass(frozen=True)
class PoseEstimate:
    rvec: Array
    tvec: Array
    camera_from_board: Array
    details: dict[str, object]

    def to_json(self) -> dict[str, object]:
        return {
            "rvec": self.rvec.reshape(3).tolist(),
            "tvec": self.tvec.reshape(3).tolist(),
            "camera_from_board": transform_payload(self.camera_from_board),
            "details": self.details,
        }


def load_board_spec(path: str | Path) -> BoardSpec:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        fail(f"failed to read board metadata {path}: {exc}")
    except json.JSONDecodeError as exc:
        fail(f"invalid JSON in board metadata {path}: {exc}")
    if not isinstance(data, Mapping):
        fail(f"board metadata {path} must be a JSON object")
    return BoardSpec.from_mapping(data)


def aruco_module() -> Any:
    if not hasattr(cv2, "aruco"):
        fail("cv2.aruco is missing. Install opencv-contrib-python.")
    return cv2.aruco


def aruco_dictionary(name: str) -> Any:
    aruco = aruco_module()
    if not hasattr(aruco, name):
        known = sorted(key for key in dir(aruco) if key.startswith("DICT_"))
        fail(f"unknown ArUco dictionary {name!r}. Examples: {', '.join(known[:12])}")
    dictionary_id = getattr(aruco, name)
    if hasattr(aruco, "getPredefinedDictionary"):
        return aruco.getPredefinedDictionary(dictionary_id)
    if hasattr(aruco, "Dictionary_get"):
        return aruco.Dictionary_get(dictionary_id)
    fail("this OpenCV build has no ArUco dictionary API")


def validate_marker_id(dictionary: object, marker_id: int) -> None:
    if marker_id < 0:
        fail("marker id must be non-negative")
    bytes_list = getattr(dictionary, "bytesList", None)
    if bytes_list is not None and marker_id >= len(bytes_list):
        fail(f"marker id {marker_id} is outside this dictionary (0..{len(bytes_list) - 1})")


def detector_parameters() -> Any:
    aruco = aruco_module()
    if hasattr(aruco, "DetectorParameters"):
        return aruco.DetectorParameters()
    if hasattr(aruco, "DetectorParameters_create"):
        return aruco.DetectorParameters_create()
    fail("this OpenCV build has no DetectorParameters API")


def detect_markers(gray: Array, dictionary: Any) -> Any:
    aruco = aruco_module()
    params = detector_parameters()
    if hasattr(aruco, "ArucoDetector"):
        return aruco.ArucoDetector(dictionary, params).detectMarkers(cast(Any, gray))
    return aruco.detectMarkers(cast(Any, gray), dictionary, parameters=params)


def create_charuco_board(spec: BoardSpec) -> Any:
    aruco = aruco_module()
    dictionary = aruco_dictionary(spec.dictionary)
    if hasattr(aruco, "CharucoBoard"):
        try:
            return aruco.CharucoBoard(
                (spec.squares_x, spec.squares_y),
                spec.square_length,
                spec.marker_length,
                dictionary,
            )
        except TypeError:
            pass
    if hasattr(aruco, "CharucoBoard_create"):
        return aruco.CharucoBoard_create(
            spec.squares_x,
            spec.squares_y,
            spec.square_length,
            spec.marker_length,
            dictionary,
        )
    fail("this OpenCV build has no ChArUco board API")


def create_grid_board(spec: BoardSpec) -> Any:
    aruco = aruco_module()
    dictionary = aruco_dictionary(spec.dictionary)
    if hasattr(aruco, "GridBoard"):
        try:
            return aruco.GridBoard(
                (spec.markers_x, spec.markers_y),
                spec.marker_length,
                spec.marker_separation,
                dictionary,
            )
        except TypeError:
            pass
    if hasattr(aruco, "GridBoard_create"):
        return aruco.GridBoard_create(
            spec.markers_x,
            spec.markers_y,
            spec.marker_length,
            spec.marker_separation,
            dictionary,
        )
    fail("this OpenCV build has no GridBoard API")


def ensure_grayscale(frame: Array) -> Array:
    image = np.asarray(frame)
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(cast(Any, image), cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(cast(Any, image), cv2.COLOR_BGRA2GRAY)
    fail("expected a grayscale, BGR, or BGRA frame")


def intrinsics_arrays_from_data(data: Mapping[str, object]) -> tuple[Array, Array]:
    try:
        camera_matrix = np.asarray(data["camera_matrix"], dtype=float).reshape(3, 3)
        dist_coeffs = np.asarray(data["dist_coeffs"], dtype=float).reshape(-1, 1)
    except KeyError as exc:
        fail(f"intrinsics data is missing {exc.args[0]!r}")
    except ValueError as exc:
        fail(f"invalid intrinsics data: {exc}")
    return camera_matrix, dist_coeffs


def load_intrinsics(path: str | Path) -> tuple[Array, Array, dict[str, object]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        fail(f"failed to read intrinsics file {path}: {exc}")
    except json.JSONDecodeError as exc:
        fail(f"invalid JSON in intrinsics file {path}: {exc}")
    if not isinstance(data, dict):
        fail(f"intrinsics file {path} must contain a JSON object")
    camera_matrix, dist_coeffs = intrinsics_arrays_from_data(data)
    return camera_matrix, dist_coeffs, data


def estimate_marker_pose(
    spec: BoardSpec,
    gray: Array,
    camera_matrix: Array,
    dist_coeffs: Array,
) -> tuple[Array, Array, dict[str, object]]:
    aruco = aruco_module()
    dictionary = aruco_dictionary(spec.dictionary)
    validate_marker_id(dictionary, spec.marker_id)
    marker_corners, marker_ids, _ = detect_markers(gray, dictionary)
    if marker_ids is None or len(marker_ids) == 0:
        fail("no ArUco markers detected")
    ids_flat = marker_ids.reshape(-1).tolist()
    selected = [index for index, marker_id in enumerate(ids_flat) if marker_id == spec.marker_id]
    if not selected:
        fail(f"marker id {spec.marker_id} was not detected; detected ids: {ids_flat}")
    if len(selected) != 1:
        fail(f"marker id {spec.marker_id} was detected more than once")
    rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
        [marker_corners[selected[0]]],
        spec.marker_length,
        np.asarray(camera_matrix, dtype=float),
        np.asarray(dist_coeffs, dtype=float),
    )
    return (
        rvecs[0].reshape(3),
        tvecs[0].reshape(3),
        {"marker_id": int(spec.marker_id), "detected_ids": ids_flat},
    )


def estimate_charuco_pose(
    spec: BoardSpec,
    gray: Array,
    camera_matrix: Array,
    dist_coeffs: Array,
    min_markers: int,
    min_corners: int,
) -> tuple[Array, Array, dict[str, object]]:
    aruco = aruco_module()
    board = create_charuco_board(spec)
    dictionary = aruco_dictionary(spec.dictionary)
    marker_corners, marker_ids, _ = detect_markers(gray, dictionary)
    if marker_ids is None or len(marker_ids) < min_markers:
        fail(f"detected fewer than {min_markers} markers")
    result = aruco.interpolateCornersCharuco(marker_corners, marker_ids, gray, board)
    count, charuco_corners, charuco_ids = result[0], result[1], result[2]
    detected = 0 if count is None else int(count)
    if charuco_ids is None or charuco_corners is None or detected < min_corners:
        fail(f"detected {detected} ChArUco corners (need at least {min_corners})")
    ok, rvec, tvec = aruco.estimatePoseCharucoBoard(
        charuco_corners,
        charuco_ids,
        board,
        np.asarray(camera_matrix, dtype=float),
        np.asarray(dist_coeffs, dtype=float),
        None,
        None,
    )
    if not ok:
        fail("estimatePoseCharucoBoard failed")
    return rvec.reshape(3), tvec.reshape(3), {"charuco_corners": detected}


def estimate_grid_pose(
    spec: BoardSpec,
    gray: Array,
    camera_matrix: Array,
    dist_coeffs: Array,
    min_markers: int,
) -> tuple[Array, Array, dict[str, object]]:
    aruco = aruco_module()
    board = create_grid_board(spec)
    dictionary = aruco_dictionary(spec.dictionary)
    marker_corners, marker_ids, _ = detect_markers(gray, dictionary)
    if marker_ids is None or len(marker_ids) < min_markers:
        fail(f"detected fewer than {min_markers} markers")
    used, rvec, tvec = aruco.estimatePoseBoard(
        marker_corners,
        marker_ids,
        board,
        np.asarray(camera_matrix, dtype=float),
        np.asarray(dist_coeffs, dtype=float),
        None,
        None,
    )
    if int(used) <= 0:
        fail("estimatePoseBoard failed")
    return rvec.reshape(3), tvec.reshape(3), {"markers_used": int(used)}


def estimate_pose_for_frame(
    frame: Array,
    board: BoardSpec | Mapping[str, object],
    camera_matrix: Array,
    dist_coeffs: Array,
    *,
    min_markers: int = 1,
    min_corners: int = 6,
) -> PoseEstimate:
    """Estimate board-to-camera pose from one RGB/BGR/grayscale frame.

    Hardware capture is intentionally not part of this function. Camera adapters only
    supply ``frame``, ``camera_matrix`` and ``dist_coeffs``; detection and pose live here.
    The returned transform follows OpenCV's convention: ``X_camera = R * X_board + t``.
    """

    spec = board if isinstance(board, BoardSpec) else BoardSpec.from_mapping(board)
    gray = ensure_grayscale(frame)
    if spec.kind == "marker":
        rvec, tvec, details = estimate_marker_pose(spec, gray, camera_matrix, dist_coeffs)
    elif spec.kind == "charuco":
        rvec, tvec, details = estimate_charuco_pose(
            spec, gray, camera_matrix, dist_coeffs, min_markers, min_corners
        )
    elif spec.kind == "grid":
        rvec, tvec, details = estimate_grid_pose(
            spec, gray, camera_matrix, dist_coeffs, min_markers
        )
    else:
        fail(f"unsupported board kind {spec.kind!r}")
    details = {**details, "board": asdict(spec)}
    return PoseEstimate(rvec, tvec, make_transform(rvec, tvec), details)
