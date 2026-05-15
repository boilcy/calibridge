from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from calibridge.errors import fail
from calibridge.pose import intrinsics_arrays_from_data


@dataclass(frozen=True)
class DeviceInfo:
    backend: str
    serial: str
    name: str
    details: dict[str, object]


@dataclass
class CameraStream:
    backend: str
    serial: str
    handle: object
    intrinsics: dict[str, object]

    def read(self, timeout_ms: int = 5000) -> np.ndarray:
        if self.backend == "realsense":
            frames = self.handle.wait_for_frames(timeout_ms)  # type: ignore[attr-defined]
            color = frames.get_color_frame()
            if not color:
                fail(f"RealSense camera {self.serial} did not return a color frame")
            return np.asanyarray(color.get_data())
        if self.backend == "orbbec":
            frame_set = self.handle.wait_for_frames(timeout_ms)  # type: ignore[attr-defined]
            color = frame_set.get_color_frame()
            if color is None:
                fail(f"Orbbec camera {self.serial} did not return a color frame")
            return orbbec_color_frame_to_bgr(color)
        fail(f"unsupported backend {self.backend!r}")

    def intrinsics_arrays(self):
        return intrinsics_arrays_from_data(self.intrinsics)

    def stop(self) -> None:
        try:
            self.handle.stop()  # type: ignore[attr-defined]
        except Exception:
            pass


def import_optional(name: str):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def realsense_info(device: object, key: object) -> str | None:
    try:
        if not device.supports(key):  # type: ignore[attr-defined]
            return None
        value = device.get_info(key)  # type: ignore[attr-defined]
    except RuntimeError:
        return None
    return str(value) if value else None


def list_realsense_devices() -> list[DeviceInfo]:
    rs = import_optional("pyrealsense2")
    if rs is None:
        return []
    devices: dict[str, DeviceInfo] = {}
    pipelines: list[object] = []
    try:
        for _ in range(8):
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            try:
                profile = pipeline.start(config)
            except RuntimeError:
                break
            pipelines.append(pipeline)
            device = profile.get_device()
            serial = realsense_info(device, rs.camera_info.serial_number)
            if serial is None:
                continue
            name = realsense_info(device, rs.camera_info.name) or "RealSense"
            details = {
                "product_line": realsense_info(device, rs.camera_info.product_line),
                "firmware_version": realsense_info(device, rs.camera_info.firmware_version),
                "physical_port": realsense_info(device, rs.camera_info.physical_port),
                "source": "pyrealsense2 stream probe",
            }
            devices[serial] = DeviceInfo("realsense", serial, name, {k: v for k, v in details.items() if v})
    finally:
        for pipeline in pipelines:
            try:
                pipeline.stop()  # type: ignore[attr-defined]
            except RuntimeError:
                pass
    return [devices[serial] for serial in sorted(devices)]


def realsense_intrinsics_from_profile(profile: object, fps: int | None) -> dict[str, object]:
    intr = profile.as_video_stream_profile().get_intrinsics()  # type: ignore[attr-defined]
    camera_matrix = [
        [float(intr.fx), 0.0, float(intr.ppx)],
        [0.0, float(intr.fy), float(intr.ppy)],
        [0.0, 0.0, 1.0],
    ]
    coeffs = [float(value) for value in getattr(intr, "coeffs", [])]
    return {
        "camera_matrix": camera_matrix,
        "dist_coeffs": coeffs,
        "dist_coeffs_order": "RealSense model-dependent order from pyrealsense2 intrinsics.coeffs",
        "width": int(intr.width),
        "height": int(intr.height),
        "fps": fps,
        "model": str(getattr(intr, "model", "unknown")),
        "source": "pyrealsense2 color stream profile",
    }


def start_realsense(serial: str, width: int, height: int, fps: int) -> CameraStream:
    rs = import_optional("pyrealsense2")
    if rs is None:
        fail("pyrealsense2 is not installed; install calibridge[realsense]")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    try:
        profile = pipeline.start(config)
        stream_profile = profile.get_stream(rs.stream.color)
        intrinsics = realsense_intrinsics_from_profile(stream_profile, fps)
    except RuntimeError as exc:
        try:
            pipeline.stop()
        except RuntimeError:
            pass
        fail(f"failed to start RealSense camera {serial}: {exc}")
    return CameraStream("realsense", serial, pipeline, intrinsics)


def load_orbbec_module():
    ob = import_optional("pyorbbecsdk")
    if ob is None:
        return None
    required = ["Context", "Pipeline", "Config", "OBSensorType", "OBFormat"]
    missing = [name for name in required if not hasattr(ob, name)]
    if missing:
        fail("pyorbbecsdk is missing required v2 APIs: " + ", ".join(missing))
    return ob


def object_count(value: object) -> int:
    if hasattr(value, "get_count"):
        return int(value.get_count())  # type: ignore[attr-defined]
    return len(value)  # type: ignore[arg-type]


def object_by_index(value: object, index: int) -> object:
    if hasattr(value, "get_device_by_index"):
        return value.get_device_by_index(index)  # type: ignore[attr-defined]
    if hasattr(value, "get_stream_profile_by_index"):
        return value.get_stream_profile_by_index(index)  # type: ignore[attr-defined]
    return value[index]  # type: ignore[index]


def orbbec_device_info(device: object) -> DeviceInfo:
    info = device.get_device_info()  # type: ignore[attr-defined]
    serial = str(info.get_serial_number())
    name = str(info.get_name())
    details: dict[str, object] = {}
    for key, method in (
        ("pid", "get_pid"),
        ("vid", "get_vid"),
        ("firmware_version", "get_firmware_version"),
        ("hardware_version", "get_hardware_version"),
        ("connection_type", "get_connection_type"),
    ):
        if hasattr(info, method):
            value = getattr(info, method)()
            details[key] = value if isinstance(value, int | float | bool) else str(value)
    return DeviceInfo("orbbec", serial, name, details)


def list_orbbec_devices() -> list[DeviceInfo]:
    ob = load_orbbec_module()
    if ob is None:
        return []
    context = ob.Context()
    device_list = context.query_devices()
    return [orbbec_device_info(object_by_index(device_list, index)) for index in range(object_count(device_list))]


def list_devices(backends: Sequence[str]) -> list[DeviceInfo]:
    devices: list[DeviceInfo] = []
    if "realsense" in backends:
        devices.extend(list_realsense_devices())
    if "orbbec" in backends:
        devices.extend(list_orbbec_devices())
    return devices


def choose_orbbec_profile(ob: object, profile_list: object, width: int, height: int, fps: int) -> object:
    ob_format = getattr(ob, "OBFormat")
    for format_name in ("BGR", "RGB", "MJPG", "YUYV", "UYVY", "NV12", "NV21", "I420"):
        fmt = getattr(ob_format, format_name, None)
        if fmt is None:
            continue
        try:
            return profile_list.get_video_stream_profile(width, height, fmt, fps)  # type: ignore[attr-defined]
        except Exception:
            continue
    fail(f"no Orbbec color profile matches {width}x{height}@{fps}")


def find_orbbec_device(context: object, serial: str) -> object:
    devices = context.query_devices()  # type: ignore[attr-defined]
    available: list[str] = []
    for index in range(object_count(devices)):
        device = object_by_index(devices, index)
        info = orbbec_device_info(device)
        available.append(info.serial)
        if info.serial == serial:
            return device
    fail(f"Orbbec camera {serial!r} not found. Available serials: {', '.join(available) or 'none'}")


def orbbec_intrinsics(profile: object, serial: str, fps: int) -> dict[str, object]:
    intr = profile.get_intrinsic()  # type: ignore[attr-defined]
    dist = profile.get_distortion()  # type: ignore[attr-defined]
    coeffs = [
        float(getattr(dist, "k1", 0.0)),
        float(getattr(dist, "k2", 0.0)),
        float(getattr(dist, "p1", 0.0)),
        float(getattr(dist, "p2", 0.0)),
        float(getattr(dist, "k3", 0.0)),
        float(getattr(dist, "k4", 0.0)),
        float(getattr(dist, "k5", 0.0)),
        float(getattr(dist, "k6", 0.0)),
    ]
    return {
        "camera_matrix": [[float(intr.fx), 0.0, float(intr.cx)], [0.0, float(intr.fy), float(intr.cy)], [0.0, 0.0, 1.0]],
        "dist_coeffs": coeffs,
        "dist_coeffs_order": "k1 k2 p1 p2 k3 k4 k5 k6",
        "width": int(intr.width),
        "height": int(intr.height),
        "fps": fps,
        "serial": serial,
        "source": "pyorbbecsdk color stream profile",
    }


def start_orbbec(serial: str, width: int, height: int, fps: int) -> CameraStream:
    ob = load_orbbec_module()
    if ob is None:
        fail("pyorbbecsdk is not installed; install calibridge[orbbec]")
    context = ob.Context()
    device = find_orbbec_device(context, serial)
    pipeline = ob.Pipeline(device)
    config = ob.Config()
    profiles = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
    profile = choose_orbbec_profile(ob, profiles, width, height, fps)
    config.enable_stream(profile)
    try:
        pipeline.start(config)
    except Exception as exc:
        fail(f"failed to start Orbbec camera {serial}: {exc}")
    return CameraStream("orbbec", serial, pipeline, orbbec_intrinsics(profile, serial, fps))


def orbbec_color_frame_to_bgr(color: object) -> np.ndarray:
    data = np.frombuffer(color.get_data(), dtype=np.uint8)  # type: ignore[attr-defined]
    width = int(color.get_width())  # type: ignore[attr-defined]
    height = int(color.get_height())  # type: ignore[attr-defined]
    get_format = getattr(color, "get_format", None)
    fmt = get_format() if get_format is not None else None
    name = getattr(fmt, "name", str(fmt)).upper()
    if "MJPG" in name or "MJPEG" in name:
        import cv2

        decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if decoded is None:
            fail("failed to decode Orbbec MJPG frame")
        return decoded
    if "RGB" in name:
        import cv2

        return cv2.cvtColor(data.reshape(height, width, 3), cv2.COLOR_RGB2BGR)
    if "BGR" in name:
        return data.reshape(height, width, 3)
    if "YUYV" in name or "YUY2" in name:
        import cv2

        return cv2.cvtColor(data.reshape(height, width, 2), cv2.COLOR_YUV2BGR_YUY2)
    fail(f"unsupported Orbbec color format {name}")


def start_camera(backend: str, serial: str, width: int, height: int, fps: int) -> CameraStream:
    if backend == "realsense":
        return start_realsense(serial, width, height, fps)
    if backend == "orbbec":
        return start_orbbec(serial, width, height, fps)
    fail("backend must be realsense or orbbec")


def warmup(cameras: Sequence[CameraStream], frames: int, timeout_ms: int) -> None:
    for _ in range(frames):
        for camera in cameras:
            camera.read(timeout_ms)


def stop_all(cameras: Sequence[CameraStream]) -> None:
    for camera in cameras:
        camera.stop()
