from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch

from common import (
    EDNET_ROOT,
    MODEL_ROOT,
    RESULT_ROOT,
    configure_imports,
    ensure_directories,
)


def load_tile(video: Path, timestamp: float, x: int, y: int, size: int) -> np.ndarray:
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
        raise ValueError(f"Tile is {tile.shape[:2]}, expected {(size, size)}")
    return tile


def to_tensor(tile: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return torch.from_numpy(chw).cuda().float().div_(255.0).unsqueeze(0)


def timed_cuda(call: Callable[[], object], warmups: int, iterations: int) -> list[float]:
    for _ in range(warmups):
        call()
    torch.cuda.synchronize()
    timings = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        end.synchronize()
        timings.append(float(start.elapsed_time(end)))
    return timings


def timed_wall(call: Callable[[], object], warmups: int, iterations: int) -> list[float]:
    for _ in range(warmups):
        call()
    timings = []
    for _ in range(iterations):
        started = time.perf_counter()
        call()
        timings.append((time.perf_counter() - started) * 1000.0)
    return timings


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int(np.ceil(len(ordered) * 0.95)) - 1)
    return {
        "mean_ms": round(statistics.mean(values), 3),
        "median_ms": round(statistics.median(values), 3),
        "p95_ms": round(ordered[p95_index], 3),
        "fps_from_mean": round(1000.0 / statistics.mean(values), 3),
    }


class TensorRTRunner:
    def __init__(self, engine_path: Path) -> None:
        configure_imports()
        import tensorrt as trt

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        trt.init_libnvinfer_plugins(self.logger, "")
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not deserialize {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.input_names = []
        self.output_names = []
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
        if len(self.input_names) != 1:
            raise ValueError(f"Expected one input, found {self.input_names}")

    def __call__(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        input_name = self.input_names[0]
        if -1 in tuple(self.engine.get_tensor_shape(input_name)):
            self.context.set_input_shape(input_name, tuple(tensor.shape))
        self.context.set_tensor_address(input_name, int(tensor.data_ptr()))
        outputs = []
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = self.trt.nptype(self.engine.get_tensor_dtype(name))
            torch_dtype = torch.from_numpy(np.empty((), dtype=dtype)).dtype
            output = torch.empty(shape, device="cuda", dtype=torch_dtype)
            self.context.set_tensor_address(name, int(output.data_ptr()))
            outputs.append(output)
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        torch.cuda.current_stream().wait_stream(self.stream)
        return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark EDNet PyTorch against TensorRT.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--timestamp", type=float, default=120.0)
    parser.add_argument("--tile-x", type=int, default=1024)
    parser.add_argument("--tile-y", type=int, default=880)
    parser.add_argument("--tile-size", type=int, default=1280)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    args = parser.parse_args()

    ensure_directories()
    configure_imports()
    from ednet import EDNet

    weights = MODEL_ROOT / "ednet-medium.pt"
    engine_path = MODEL_ROOT / f"ednet-medium-1280-{args.precision}.engine"
    if not weights.exists() or not engine_path.exists():
        raise FileNotFoundError("Run export_onnx.py and build_engine.py first")

    tile = load_tile(
        args.video, args.timestamp, args.tile_x, args.tile_y, args.tile_size
    )
    tensor = to_tensor(tile)
    model_wrapper = EDNet(str(weights))
    torch_model = model_wrapper.model.eval().cuda()

    def torch_raw() -> torch.Tensor:
        with torch.inference_mode():
            result = torch_model(tensor)
            return result[0] if isinstance(result, (tuple, list)) else result

    runner = TensorRTRunner(engine_path)

    torch_output = torch_raw()
    trt_output = runner(tensor)[0]
    torch.cuda.synchronize()
    if tuple(torch_output.shape) != tuple(trt_output.shape):
        raise ValueError(
            f"Output shape mismatch: PyTorch {tuple(torch_output.shape)}, "
            f"TensorRT {tuple(trt_output.shape)}"
        )
    difference = (torch_output.float() - trt_output.float()).abs()

    raw_torch_times = timed_cuda(torch_raw, args.warmups, args.iterations)
    trt_times = timed_cuda(lambda: runner(tensor), args.warmups, args.iterations)

    def existing_predict() -> object:
        return model_wrapper.predict(
            source=tile,
            imgsz=args.tile_size,
            conf=0.15,
            iou=0.70,
            max_det=1000,
            device="0",
            half=False,
            verbose=False,
        )

    predict_times = timed_wall(existing_predict, 1, max(3, args.iterations // 2))
    result = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "precision": args.precision,
        },
        "sample": {
            "video": str(args.video.resolve()),
            "timestamp_seconds": args.timestamp,
            "tile": [args.tile_x, args.tile_y, args.tile_size, args.tile_size],
            "iterations": args.iterations,
        },
        "existing_predict": summarize(predict_times),
        "pytorch_raw": summarize(raw_torch_times),
        "tensorrt_raw": summarize(trt_times),
        "raw_speedup": round(
            statistics.mean(raw_torch_times) / statistics.mean(trt_times), 3
        ),
        "agreement": {
            "output_shape": list(torch_output.shape),
            "mean_absolute_error": float(difference.mean().item()),
            "max_absolute_error": float(difference.max().item()),
        },
    }
    output = RESULT_ROOT / f"benchmark-{args.precision}.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
