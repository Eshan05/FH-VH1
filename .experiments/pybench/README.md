# Inference benchmarks

Run from the repository root with the project GPU environment. The scripts
live here; the interpreter, captures and reports stay under `artifacts/pybench/`.

- `measure.py` takes L1 arguments. For `tiles.py`, pass the integer tile
  batch size before the L1 arguments (e.g. `tiles.py 1 --help`). Use a distinct
  `--output-dir` under `artifacts/pybench/` for each run.
- `multi_trt.py` uses the sibling EDNet TensorRT benchmark and writes
  `artifacts/pybench/multi_trt.aligned.json`.
- `reuse.py` produces the fixed tile-reuse runs under `artifacts/pybench/reuse/`.
  Run `check_reuse.py` afterwards to compare them against the full-tile runs.
  A complete nine-row comparison writes `comparison.json` there.

These are GPU experiments, not prerequisites for opening a saved dashboard.
