from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from common import RESULT_ROOT, ensure_directories


def main() -> None:
    ensure_directories()
    video = Path("dataset/Intersection_Merged.MP4")
    timestamp = 120.0
    x, y, size = 1024, 880, 1280

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(video)
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise RuntimeError(f"Could not read {video} at {timestamp}s")

    tile = frame[y : y + size, x : x + size]
    if tile.shape[:2] != (size, size):
        raise ValueError(f"Unexpected tile shape: {tile.shape}")
    tensor = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    tensor = np.ascontiguousarray(tensor, dtype=np.float32) / 255.0

    output = RESULT_ROOT / "intersection-t120-tile-1280-fp32.bin"
    tensor.tofile(output)
    metadata = {
        "output": str(output.resolve()),
        "video": str(video.resolve()),
        "timestamp_seconds": timestamp,
        "tile": [x, y, size, size],
        "shape": [1, 3, size, size],
        "dtype": "float32",
        "bytes": output.stat().st_size,
    }
    (RESULT_ROOT / "cpp-input.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
