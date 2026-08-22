"""Single-tile FP32 EDNet-M inference. TensorRT is an optional dependency."""

from pathlib import Path

import cv2
import numpy as np
import torch


class EDNetEngine:
    def __init__(self, path: Path, device: str, size: int) -> None:
        if path.suffix != ".engine" or not path.is_file():
            raise ValueError("Pass a trusted EDNet-M .engine file with --model")
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError("Install TensorRT or use --backend ednet with .pt weights") from exc

        self.device = torch.device("cuda", int(device))
        self.size = size
        with torch.cuda.device(self.device):
            self.logger = trt.Logger(trt.Logger.ERROR)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
            if self.engine is None:
                raise RuntimeError("Cannot load engine; rebuild for this GPU and TensorRT version")
            expected = {
                "images": (trt.TensorIOMode.INPUT, (1, 3, size, size)),
                "output0": (trt.TensorIOMode.OUTPUT, (1, 300, 6)),
            }
            if self.engine.num_io_tensors != 2:
                raise ValueError("Expected one EDNet input and one output")
            for i in range(2):
                name = self.engine.get_tensor_name(i)
                signature = (self.engine.get_tensor_mode(name), tuple(self.engine.get_tensor_shape(name)))
                if expected.get(name) != signature or self.engine.get_tensor_dtype(name) != trt.float32:
                    raise ValueError(f"Incompatible EDNet FP32 tensor: {name} {signature}")
            self.context = self.engine.create_execution_context()
            self.stream = torch.cuda.Stream(device=self.device)
            self.output = torch.empty((1, 300, 6), dtype=torch.float32, device=self.device)
            if self.context is None or not self.context.set_tensor_address("output0", self.output.data_ptr()):
                raise RuntimeError("Could not initialize EDNet TensorRT context")

    def __call__(self, tile: np.ndarray) -> np.ndarray:
        if tile.shape != (self.size, self.size, 3):
            raise ValueError(f"EDNet engine requires full {self.size}px square BGR tiles")
        rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
        with torch.cuda.stream(self.stream):
            image = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).to(self.device).float().div_(255)
            if not self.context.set_tensor_address("images", image.data_ptr()):
                raise RuntimeError("Could not bind EDNet input")
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("EDNet TensorRT execution failed")
            return self.output[0].cpu().numpy()
