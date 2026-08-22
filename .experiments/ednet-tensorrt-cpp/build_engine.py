from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import MODEL_ROOT, configure_imports, ensure_directories


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an EDNet TensorRT engine.")
    parser.add_argument("--onnx", type=Path, default=MODEL_ROOT / "ednet-medium.onnx")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--workspace-gb", type=float, default=1.0)
    parser.add_argument("--optimization-level", type=int, choices=range(0, 6), default=5)
    args = parser.parse_args()

    ensure_directories()
    configure_imports()
    import tensorrt as trt

    onnx_path = args.onnx
    if args.precision == "fp16" and args.onnx == MODEL_ROOT / "ednet-medium.onnx":
        onnx_path = MODEL_ROOT / "ednet-medium-fp16.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"Prepare ONNX first: {onnx_path}")

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    # Explicit batch is mandatory (and its flag was removed) in TensorRT 10+.
    explicit_batch = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    network_flags = 0 if explicit_batch is None else 1 << int(explicit_batch)
    network = builder.create_network(network_flags)
    parser_ = trt.OnnxParser(network, logger)
    if not parser_.parse(onnx_path.read_bytes()):
        errors = "\n".join(str(parser_.get_error(i)) for i in range(parser_.num_errors))
        raise RuntimeError(f"TensorRT could not parse the ONNX graph:\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, int(args.workspace_gb * (1 << 30))
    )
    config.builder_optimization_level = args.optimization_level
    # TensorRT 11 is strongly typed; FP16 is encoded in the ModelOpt ONNX graph.

    engine_path = MODEL_ROOT / f"ednet-medium-1280-{args.precision}.engine"
    started = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build returned no serialized engine")
    engine_path.write_bytes(serialized)

    inputs = [
        {
            "name": network.get_input(index).name,
            "shape": list(network.get_input(index).shape),
            "dtype": str(network.get_input(index).dtype),
        }
        for index in range(network.num_inputs)
    ]
    outputs = [
        {
            "name": network.get_output(index).name,
            "shape": list(network.get_output(index).shape),
            "dtype": str(network.get_output(index).dtype),
        }
        for index in range(network.num_outputs)
    ]
    summary = {
        "tensorrt": trt.__version__,
        "onnx": str(onnx_path.resolve()),
        "engine": str(engine_path.resolve()),
        "precision": args.precision,
        "workspace_gb": args.workspace_gb,
        "optimization_level": args.optimization_level,
        "build_seconds": round(time.perf_counter() - started, 3),
        "engine_bytes": engine_path.stat().st_size,
        "inputs": inputs,
        "outputs": outputs,
    }
    (MODEL_ROOT / f"build-{args.precision}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
