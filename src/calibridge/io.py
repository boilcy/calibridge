from __future__ import annotations

import json
import glob as glob_module
from pathlib import Path
from typing import Iterable

import cv2

from calibridge.errors import fail


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_COLLECTED_IMAGES = 10000


def save_json(data: object, path: Path | None) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if path is None:
        print(text, end="")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_image(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        fail(f"failed to read image {path}")
    return image


def collect_images(paths: Iterable[Path]) -> list[Path]:
    result: list[Path] = []
    for path in paths:
        if path.is_dir():
            result.extend(
                sorted(
                    child
                    for child in path.iterdir()
                    if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES
                )
            )
        elif path.exists():
            result.append(path)
        else:
            matches = sorted(Path(match) for match in glob_module.glob(str(path)))
            result.extend(matches)
    images = sorted(
        path
        for path in dict.fromkeys(result)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) > MAX_COLLECTED_IMAGES:
        fail(f"too many images matched ({len(images)} > {MAX_COLLECTED_IMAGES})")
    return images
