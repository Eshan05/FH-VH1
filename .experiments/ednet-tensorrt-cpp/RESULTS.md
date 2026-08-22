# EDNet TensorRT/C++ Benchmark

Tested on the GTX 1650 with one real 1280 x 1280 road tile from
`Intersection_Merged.MP4` at 120 seconds. The validated pipeline and dataset
were not modified.

| Runtime | Mean per tile | Throughput | Relative to raw PyTorch |
| --- | ---: | ---: | ---: |
| Existing EDNet `predict()` | 212.940 ms | 4.696 FPS | Includes wrapper work |
| Raw PyTorch CUDA FP32 | 208.721 ms | 4.791 FPS | 1.000x |
| TensorRT FP32 via Python | 148.422 ms | 6.738 FPS | 1.406x |
| TensorRT FP32 via standalone C++ | 148.632 ms | 6.728 FPS | 1.405x |

TensorRT matched PyTorch closely on the full `(1, 300, 6)` output:

- Mean absolute error: `0.000002979`
- Maximum absolute error: `0.00012207`

## Decision

TensorRT FP32 is worthwhile: it removes about 29% of raw inference time. A
standalone C++ caller does not improve engine latency; its result is within
measurement noise of the Python binding because both invoke the same native
C++/CUDA engine.

Keep Python orchestration and integrate the TensorRT engine only after a
multi-frame detection/tracking regression check. This preserves iteration speed
while gaining the useful part of the optimization.

FP16 was not selected. NVIDIA ModelOpt converted 96.43% of nodes, but TensorRT
spent more than 14 minutes compiling only its first internal stage on this
non-Tensor-Core GPU. The optional build was stopped because FP32 already met the
quality goal and the expected FP16 return was poor.
