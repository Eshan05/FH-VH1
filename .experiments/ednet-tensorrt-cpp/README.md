# EDNet TensorRT/C++ Experiment

This experiment is intentionally isolated from the validated Python pipeline.
It reuses the selected EDNet-M checkpoint but does not modify the checkpoint,
project environment, L1 code, or submission artifacts.

## Goal

Measure whether TensorRT improves the actual detector bottleneck on the GTX 1650
before investing in a C++ streaming runtime.

The benchmark separates three costs:

1. Existing EDNet `predict()` latency, including preprocessing and postprocessing.
2. Raw PyTorch CUDA model latency on an already-prepared 1280 px road tile.
3. Raw TensorRT CUDA engine latency on the identical tensor.

TensorRT is native C++/CUDA even when invoked through its Python bindings. A C++
caller cannot materially improve the engine itself, so the engine is benchmarked
first. The C++ runtime is the next step only if the engine wins.

## Isolated Dependencies

Dependencies are installed under `python-packages/`, not the main `.venv`:

```powershell
uv pip install --target .experiments/ednet-tensorrt-cpp/python-packages `
  onnx onnxscript tensorrt-cu12
```

## Run

```powershell
uv run python .experiments/ednet-tensorrt-cpp/export_onnx.py

uv run python .experiments/ednet-tensorrt-cpp/build_engine.py `
  --precision fp32

# Optional TensorRT 11 FP16 comparison
uv run python .experiments/ednet-tensorrt-cpp/convert_fp16.py
uv run python .experiments/ednet-tensorrt-cpp/build_engine.py `
  --precision fp16

uv run python .experiments/ednet-tensorrt-cpp/benchmark.py `
  dataset/Intersection_Merged.MP4 `
  --timestamp 120 --iterations 20
```

The standalone C++ benchmark uses only isolated headers and libraries:

```powershell
uv pip install --target .experiments/ednet-tensorrt-cpp/python-packages `
  nvidia-cuda-runtime-cu12 nvidia-cuda-nvcc-cu12

powershell -File .experiments/ednet-tensorrt-cpp/native/make_import_libs.ps1
cmake -S .experiments/ednet-tensorrt-cpp/native `
  -B .experiments/ednet-tensorrt-cpp/native/build `
  -G "Visual Studio 17 2022" -A x64
cmake --build .experiments/ednet-tensorrt-cpp/native/build --config Release
```

Results are written to `results/benchmark-{precision}.json`. All generated models, engines,
and results remain under this ignored experiment directory.

## Precision Policy

FP32 is the required baseline. FP16 is benchmarked separately because the GTX
1650 has no Tensor Cores and the existing PyTorch FP16 test was slower. INT8 is
not accepted without a representative calibration set and a small-object recall
comparison.

Measured results and the integration decision are in `RESULTS.md`.
