from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from calibridge.errors import fail

Array = NDArray[np.generic]


def numpy_to_list(value: Array) -> list[object]:
    return np.asarray(value, dtype=float).tolist()


def make_transform(rvec: Array, tvec: Array) -> Array:
    rotation, _ = cv2.Rodrigues(cast(Any, np.asarray(rvec, dtype=float).reshape(3, 1)))
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(tvec, dtype=float).reshape(3)
    return transform


def invert_transform(transform: Array) -> Array:
    matrix = np.asarray(transform, dtype=float).reshape(4, 4)
    inverse = np.eye(4, dtype=float)
    inverse[:3, :3] = matrix[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ matrix[:3, 3]
    return inverse


def quaternion_from_matrix(rotation: Array, order: str = "xyzw") -> list[float]:
    r = np.asarray(rotation, dtype=float).reshape(3, 3)
    trace = float(np.trace(r))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (r[2, 1] - r[1, 2]) / scale
        qy = (r[0, 2] - r[2, 0]) / scale
        qz = (r[1, 0] - r[0, 1]) / scale
    else:
        axis = int(np.argmax(np.diag(r)))
        if axis == 0:
            scale = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            qw = (r[2, 1] - r[1, 2]) / scale
            qx = 0.25 * scale
            qy = (r[0, 1] + r[1, 0]) / scale
            qz = (r[0, 2] + r[2, 0]) / scale
        elif axis == 1:
            scale = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            qw = (r[0, 2] - r[2, 0]) / scale
            qx = (r[0, 1] + r[1, 0]) / scale
            qy = 0.25 * scale
            qz = (r[1, 2] + r[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            qw = (r[1, 0] - r[0, 1]) / scale
            qx = (r[0, 2] + r[2, 0]) / scale
            qy = (r[1, 2] + r[2, 1]) / scale
            qz = 0.25 * scale

    quat = np.asarray([qx, qy, qz, qw], dtype=float)
    norm = float(np.linalg.norm(quat))
    if norm == 0.0:
        fail("failed to compute quaternion")
    qx, qy, qz, qw = (quat / norm).tolist()
    if order == "wxyz":
        return [qw, qx, qy, qz]
    if order != "xyzw":
        fail("quaternion order must be xyzw or wxyz")
    return [qx, qy, qz, qw]


def matrix_to_vector7(transform: Array, order: str = "xyzw") -> list[float]:
    matrix = np.asarray(transform, dtype=float).reshape(4, 4)
    return matrix[:3, 3].tolist() + quaternion_from_matrix(matrix[:3, :3], order)


def vector7_to_matrix(values: Sequence[float], order: str = "xyzw") -> Array:
    if len(values) != 7:
        fail("7-vector transform must contain tx ty tz and a quaternion")
    tx, ty, tz = [float(v) for v in values[:3]]
    if order == "wxyz":
        qw, qx, qy, qz = [float(v) for v in values[3:]]
    elif order == "xyzw":
        qx, qy, qz, qw = [float(v) for v in values[3:]]
    else:
        fail("quaternion order must be xyzw or wxyz")

    quat = np.asarray([qx, qy, qz, qw], dtype=float)
    norm = float(np.linalg.norm(quat))
    if norm == 0.0:
        fail("quaternion norm is zero")
    qx, qy, qz, qw = (quat / norm).tolist()
    rotation = np.asarray(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=float,
    )
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = [tx, ty, tz]
    return matrix


def parse_number_list(text: str) -> list[float]:
    return [float(item) for item in text.replace(";", ",").replace(" ", ",").split(",") if item]


def parse_transform(value: str, order: str = "xyzw") -> Array:
    path = Path(value)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            fail(f"failed to read transform file {path}: {exc}")
        except json.JSONDecodeError as exc:
            fail(f"invalid JSON in transform file {path}: {exc}")
        if isinstance(data, list):
            values = [float(v) for v in data]
        elif isinstance(data, dict):
            if "matrix" in data:
                return np.asarray(data["matrix"], dtype=float).reshape(4, 4)
            if "transform" in data:
                return np.asarray(data["transform"], dtype=float).reshape(4, 4)
            if "vector7" in data:
                values = [float(v) for v in data["vector7"]]
            else:
                fail(f"{path} must contain matrix, transform, vector7, or a flat list")
        else:
            fail(f"unsupported transform JSON in {path}")
    else:
        values = parse_number_list(value)

    if len(values) == 16:
        return np.asarray(values, dtype=float).reshape(4, 4)
    if len(values) == 7:
        return vector7_to_matrix(values, order)
    fail("transform must be a JSON file, 16-number matrix, or 7-vector")


def average_rotation(rotations: Sequence[Array]) -> Array:
    accumulator = np.zeros((3, 3), dtype=float)
    for rotation in rotations:
        accumulator += np.asarray(rotation, dtype=float).reshape(3, 3)
    u, _, vt = np.linalg.svd(accumulator)
    averaged = u @ vt
    if np.linalg.det(averaged) < 0:
        u[:, -1] *= -1.0
        averaged = u @ vt
    return averaged


def average_transforms(transforms: Sequence[Array]) -> Array:
    if not transforms:
        fail("no valid transforms to average")
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = average_rotation([t[:3, :3] for t in transforms])
    translations = np.asarray([t[:3, 3] for t in transforms], dtype=float)
    matrix[:3, 3] = np.mean(translations, axis=0)
    return matrix


def transform_payload(transform: Array, order: str = "xyzw") -> dict[str, object]:
    return {
        "matrix": numpy_to_list(np.asarray(transform, dtype=float).reshape(4, 4)),
        "vector7": matrix_to_vector7(transform, order),
        "vector7_layout": "tx ty tz qx qy qz qw" if order == "xyzw" else "tx ty tz qw qx qy qz",
    }
