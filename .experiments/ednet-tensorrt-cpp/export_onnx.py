from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from common import (
    EDNET_ROOT,
    MODEL_ROOT,
    configure_imports,
    ensure_directories,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an isolated EDNet-M ONNX model.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=EDNET_ROOT / "pretrained" / "medium.pt",
    )
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    ensure_directories()
    configure_imports()
    from ednet import EDNet

    isolated_weights = MODEL_ROOT / "ednet-medium.pt"
    if not isolated_weights.exists() or isolated_weights.stat().st_size != args.weights.stat().st_size:
        shutil.copy2(args.weights, isolated_weights)

    started = time.perf_counter()
    model = EDNet(str(isolated_weights))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=args.image_size,
            batch=1,
            dynamic=False,
            simplify=False,
            opset=args.opset,
            device="0",
            half=False,
        )
    )
    summary = {
        "source_weights": str(args.weights.resolve()),
        "isolated_weights": str(isolated_weights.resolve()),
        "onnx": str(exported.resolve()),
        "image_size": args.image_size,
        "opset": args.opset,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (MODEL_ROOT / "export.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

