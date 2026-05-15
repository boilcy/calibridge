from __future__ import annotations

import json
import math
import zlib
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from calibridge.errors import fail
from calibridge.pose import BoardSpec, aruco_dictionary, aruco_module, create_charuco_board, create_grid_board, ensure_grayscale, validate_marker_id

PAGE_SIZES_MM: dict[str, tuple[float, float]] = {
    "A0": (841.0, 1189.0),
    "A1": (594.0, 841.0),
    "A2": (420.0, 594.0),
    "A3": (297.0, 420.0),
    "A4": (210.0, 297.0),
    "A5": (148.0, 210.0),
    "B0": (1000.0, 1414.0),
    "B1": (707.0, 1000.0),
    "B2": (500.0, 707.0),
    "B3": (353.0, 500.0),
    "B4": (250.0, 353.0),
    "B5": (176.0, 250.0),
    "LETTER": (215.9, 279.4),
}
MAX_BOARD_PIXELS = 100_000_000


def mm_to_px(mm: float, dpi: int) -> int:
    return max(1, int(round(mm / 25.4 * dpi)))


def draw_board_image(board: object, width_px: int, height_px: int, border_bits: int) -> np.ndarray:
    size = (int(width_px), int(height_px))
    generate = getattr(board, "generateImage", None)
    if generate is not None:
        try:
            return generate(size, marginSize=0, borderBits=border_bits)
        except TypeError:
            return generate(size)
    draw = getattr(board, "draw", None)
    if draw is not None:
        return draw(size, marginSize=0, borderBits=border_bits)
    fail("this OpenCV board object has no draw/generateImage API")


def draw_single_marker(spec: BoardSpec, side_px: int, border_bits: int) -> np.ndarray:
    aruco = aruco_module()
    dictionary = aruco_dictionary(spec.dictionary)
    validate_marker_id(dictionary, spec.marker_id)
    if hasattr(aruco, "generateImageMarker"):
        try:
            return aruco.generateImageMarker(dictionary, spec.marker_id, side_px, borderBits=border_bits)
        except TypeError:
            return aruco.generateImageMarker(dictionary, spec.marker_id, side_px)
    if hasattr(aruco, "drawMarker"):
        return aruco.drawMarker(dictionary, spec.marker_id, side_px, borderBits=border_bits)
    fail("this OpenCV build has no marker image generation API")


def board_physical_size_mm(spec: BoardSpec) -> tuple[float, float]:
    if spec.kind == "charuco":
        return spec.squares_x * spec.square_length * 1000.0, spec.squares_y * spec.square_length * 1000.0
    if spec.kind == "grid":
        width = spec.markers_x * spec.marker_length + (spec.markers_x - 1) * spec.marker_separation
        height = spec.markers_y * spec.marker_length + (spec.markers_y - 1) * spec.marker_separation
        return width * 1000.0, height * 1000.0
    if spec.kind == "marker":
        side = spec.marker_length * 1000.0
        return side, side
    fail(f"unsupported board kind {spec.kind!r}")


def paste_center(canvas: np.ndarray, image: np.ndarray, margin_px: int) -> tuple[int, int]:
    canvas_h, canvas_w = canvas.shape[:2]
    image_h, image_w = image.shape[:2]
    if image_w > canvas_w - 2 * margin_px or image_h > canvas_h - 2 * margin_px:
        fail("board does not fit on the page; reduce size or enable --scale-to-fit")
    x = (canvas_w - image_w) // 2
    y = (canvas_h - image_h) // 2
    canvas[y : y + image_h, x : x + image_w] = image
    return x, y


def write_grayscale_pdf(image: np.ndarray, output: Path, width_mm: float, height_mm: float) -> None:
    gray = ensure_grayscale(image)
    height_px, width_px = gray.shape[:2]
    width_pt = width_mm / 25.4 * 72.0
    height_pt = height_mm / 25.4 * 72.0
    content = f"q\n{width_pt:.6f} 0 0 {height_pt:.6f} 0 0 cm\n/Im0 Do\nQ\n".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width_pt:.6f} {height_pt:.6f}] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>").encode("ascii"),
        b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n" + content + b"endstream",
        (f"<< /Type /XObject /Subtype /Image /Width {width_px} /Height {height_px} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length ").encode("ascii")
        + str(len(zlib.compress(gray.tobytes()))).encode("ascii")
        + b" >>\nstream\n"
        + zlib.compress(gray.tobytes())
        + b"endstream",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        handle.write(b"%PDF-1.4\n")
        offsets: list[int] = []
        for index, obj in enumerate(objects, start=1):
            offsets.append(handle.tell())
            handle.write(f"{index} 0 obj\n".encode("ascii"))
            handle.write(obj)
            handle.write(b"\nendobj\n")
        xref = handle.tell()
        handle.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        handle.write(b"0000000000 65535 f \n")
        for offset in offsets:
            handle.write(f"{offset:010d} 00000 n \n".encode("ascii"))
        handle.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))


def generate_board(
    spec: BoardSpec,
    output: Path,
    *,
    page: str = "A4",
    landscape: bool = False,
    dpi: int = 300,
    margin_mm: float = 10.0,
    scale_to_fit: bool = False,
    border_bits: int = 1,
    metadata: Path | None = None,
) -> dict[str, object]:
    validate_board_request(spec, dpi, margin_mm, border_bits)
    page_key = page.upper()
    if page_key not in PAGE_SIZES_MM:
        fail(f"unknown page size {page!r}; known sizes: {', '.join(PAGE_SIZES_MM)}")
    page_w_mm, page_h_mm = PAGE_SIZES_MM[page_key]
    if landscape:
        page_w_mm, page_h_mm = page_h_mm, page_w_mm

    page_w_px = mm_to_px(page_w_mm, dpi)
    page_h_px = mm_to_px(page_h_mm, dpi)
    margin_px = mm_to_px(margin_mm, dpi)
    board_w_mm, board_h_mm = board_physical_size_mm(spec)
    board_w_px = mm_to_px(board_w_mm, dpi)
    board_h_px = mm_to_px(board_h_mm, dpi)
    max_w = page_w_px - 2 * margin_px
    max_h = page_h_px - 2 * margin_px
    scale = 1.0
    if page_w_px * page_h_px > MAX_BOARD_PIXELS:
        fail(f"page raster would be too large ({page_w_px}x{page_h_px}); reduce --dpi")
    if board_w_px > max_w or board_h_px > max_h:
        if not scale_to_fit:
            fail("board does not fit on page; use --scale-to-fit or smaller dimensions")
        scale = min(max_w / board_w_px, max_h / board_h_px)
        board_w_px = max(1, int(round(board_w_px * scale)))
        board_h_px = max(1, int(round(board_h_px * scale)))
    metadata_spec = scaled_spec(spec, scale)

    if spec.kind == "charuco":
        image = draw_board_image(create_charuco_board(spec), board_w_px, board_h_px, border_bits)
    elif spec.kind == "grid":
        image = draw_board_image(create_grid_board(spec), board_w_px, board_h_px, border_bits)
    elif spec.kind == "marker":
        image = draw_single_marker(spec, board_w_px, border_bits)
    else:
        fail(f"unsupported board kind {spec.kind!r}")

    canvas = np.full((page_h_px, page_w_px), 255, dtype=np.uint8)
    x, y = paste_center(canvas, ensure_grayscale(image), margin_px)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".pdf":
        write_grayscale_pdf(canvas, output, page_w_mm, page_h_mm)
    elif not cv2.imwrite(str(output), canvas):
        fail(f"failed to write {output}")

    payload = {
        **asdict(metadata_spec),
        "page": {"name": page_key, "width_mm": page_w_mm, "height_mm": page_h_mm, "dpi": dpi, "margin_mm": margin_mm},
        "placement_px": {"x": x, "y": y, "width": board_w_px, "height": board_h_px},
        "print_scale": scale,
        "warning": "Print at 100% / actual size. Disable printer fit-to-page scaling.",
    }
    sidecar = metadata if metadata is not None else output.with_suffix(output.suffix + ".json")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def scaled_spec(spec: BoardSpec, scale: float) -> BoardSpec:
    if scale == 1.0:
        return spec
    return replace(
        spec,
        square_length=spec.square_length * scale,
        marker_length=spec.marker_length * scale,
        marker_separation=spec.marker_separation * scale,
    )


def require_finite_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        fail(f"{name} must be a finite positive number")


def validate_board_request(spec: BoardSpec, dpi: int, margin_mm: float, border_bits: int) -> None:
    if dpi < 50 or dpi > 1200:
        fail("dpi must be between 50 and 1200")
    if border_bits < 1 or border_bits > 10:
        fail("border bits must be between 1 and 10")
    if not math.isfinite(margin_mm) or margin_mm < 0.0:
        fail("margin must be a finite non-negative number")
    require_finite_positive("marker length", spec.marker_length)
    if spec.marker_length > 1.0:
        fail("marker length must be no larger than 1 meter")
    if spec.kind == "charuco":
        require_finite_positive("square length", spec.square_length)
        if spec.square_length > 1.0:
            fail("square length must be no larger than 1 meter")
        if spec.squares_x < 2 or spec.squares_y < 2 or spec.squares_x > 100 or spec.squares_y > 100:
            fail("ChArUco squares must be between 2 and 100 in each direction")
    elif spec.kind == "grid":
        if spec.markers_x < 1 or spec.markers_y < 1 or spec.markers_x > 100 or spec.markers_y > 100:
            fail("grid markers must be between 1 and 100 in each direction")
        if not math.isfinite(spec.marker_separation) or spec.marker_separation < 0.0:
            fail("marker separation must be a finite non-negative number")
    elif spec.kind != "marker":
        fail(f"unsupported board kind {spec.kind!r}")
