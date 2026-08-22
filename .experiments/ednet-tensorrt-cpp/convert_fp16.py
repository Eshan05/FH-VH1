from __future__ import annotations

import json
import time

from common import MODEL_ROOT, configure_imports, ensure_directories


def main() -> None:
    ensure_directories()
    configure_imports()

    import modelopt.onnx.autocast as autocast
    import onnx

    source = MODEL_ROOT / "ednet-medium.onnx"
    output = MODEL_ROOT / "ednet-medium-fp16.onnx"
    if not source.exists():
        raise FileNotFoundError(f"Export ONNX first: {source}")

    started = time.perf_counter()
    model = autocast.convert_to_mixed_precision(
        onnx_path=str(source),
        low_precision_type="fp16",
        keep_io_types=True,
    )
    onnx.save(model, output)
    summary = {
        "source": str(source.resolve()),
        "output": str(output.resolve()),
        "converter": "NVIDIA ModelOpt AutoCast",
        "keep_io_types": True,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "output_bytes": output.stat().st_size,
    }
    (MODEL_ROOT / "convert-fp16.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
