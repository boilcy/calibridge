from __future__ import annotations

import json
from pathlib import Path

import cv2

from calibridge import estimate_pose_for_frame
from calibridge.pose import load_board_spec, load_intrinsics


IMAGE = Path("examples/out/frame.png")
BOARD_METADATA = Path("examples/out/charuco-a4.pdf.json")
INTRINSICS = Path("examples/out/intrinsics.json")
OUTPUT = Path("examples/out/pose.json")


def main() -> None:
    frame = cv2.imread(str(IMAGE), cv2.IMREAD_COLOR)
    if frame is None:
        raise SystemExit(f"missing image: {IMAGE}")

    board = load_board_spec(BOARD_METADATA)
    camera_matrix, dist_coeffs, intrinsics = load_intrinsics(INTRINSICS)
    estimate = estimate_pose_for_frame(frame, board, camera_matrix, dist_coeffs)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(
            {
                "image": str(IMAGE),
                "intrinsics": intrinsics,
                "board": board.__dict__,
                **estimate.to_json(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
