# Video Intelligence

Quality-focused road-user detection and tracking for the FlytBase Visual
Intelligence Hackathon. The L1 pipeline analyzes 4K drone video with
aerial-trained EDNet detections, scene masks, tiled inference, FastTrack, class
voting, and trajectory export. L2 extends those IDs with track-level colour and
telemetry-grounded speed and acceleration in real units.

## Shared Intersection tracking (L3/L4)

**[Unified map and camera replay](docs/network_replay.md)** is the review entry
point. Inspect a qualifying movement on the road map and in the footage at
the same sample, then compare it with the traffic, section and queue metrics.
The standalone L3 and L4 exports remain available for experiments.

Use one 4K detection pass and one ID set for both levels. The offline
linker recovers supported rider and light-vehicle paths from the original
proposals, including auto-rickshaws that alternate between detector classes.
L2 computes kinematics once; L3 reads valid speeds and L4 also keeps
observations without speeds.
For example, with the local TensorRT engine and full DJI telemetry:

```powershell
rtk proxy python -m video_intelligence.pipeline --video artifacts/originals/Intersection_Merged.MP4 --start-frame 10800 --samples 36 --telemetry artifacts/l3/verified/intersection.srt --output-dir artifacts/shared-demo
```

Reuse `--capture artifacts/shared-demo/capture.npz` instead of the video and
window arguments to rerun without inference. The defaults are `--tracking
reconciled --vehicle-labels compact --movement-method endpoint --queue-method
continuity`. Each can be changed independently. Ambiguous car/rickshaw tracks
display as cars without rewriting the raw labels. Compare with `--tracking
linked --vehicle-labels tracker` for the prior behavior. The original 720p map replay
below remains a historical baseline, not another detector for the shared run.

[L3/L4 commands, interchangeable methods and original experiment harnesses](docs/level_methods.md)

[Inspect a movement, replay a crossing or reproduce the labelled checks](docs/movement_replay.md)

[L1 and L2 experiment catalogue and replay commands](.experiments/l1-l2/README.md)

[Rickshaw tracking and classification study](.experiments/spatial-grounding/accuracy/rickshaw.md)

See the [integrated map and evaluation](.experiments/spatial-grounding/transfer-oblique/integrated/README.md).
See [inference benchmarks](.experiments/pybench/README.md) for the tile and TensorRT runners.
Project experiments live under `.experiments/`; local footage, detector installs,
environments and rendered videos are intentionally excluded from Git.

## Setup

```powershell
uv sync
git clone https://github.com/zsniko/EDNet .experiments/EDNet
```

The submission archive already contains the attributed EDNet source and selected
Medium checkpoint, so the clone step is only needed for a clean repository checkout.

The input videos belong in `dataset/`. Datasets, downloaded weights, previews,
and experiment checkouts are ignored by Git.

## Primary L1 Run

```powershell
uv run python main.py dataset/Intersection_Merged.MP4 `
  --backend ednet `
  --model .experiments/EDNet/pretrained/medium.pt `
  --start 120 --duration 10 --stride 6 `
  --mode tiled --tile-size 1280 --image-size 1280 `
  --confidence 0.15 --track-high-confidence 0.35 `
  --tracker fasttrack --output-dir artifacts/l1/current
```

Use `dataset/Multi_Road_Merged.MP4` for the angled view. The configured scene
mask causes irrelevant tile regions to be skipped automatically. Add
`--show-roi` only when validating the mask.

The run writes:

- `tracked.mp4`: annotated preview with persistent IDs and traces.
- `tracks.csv`: full-resolution boxes, ground points, timestamps, and classes.
- `track_summaries.csv`: per-ID first/last ground points, duration, and observations.
- `summary.json`: configuration, runtime, track counts, and output paths.

Inspect continuity and duplicate-track proxies with:

```powershell
uv run python -m scripts.analyze_tracks artifacts/l1/current/tracks.csv
```

YOLO26m remains available as the generic control by omitting `--backend ednet`
and using `--model yolo26m.pt`.

### Optional EDNet-M TensorRT backend

Use a trusted, locally built FP32 engine for this GPU and TensorRT version.
The tested export uses static RGB input `images` (1, 3, 1280, 1280), normalized
to [0, 1], and end-to-end `output0` (1, 300, 6) in EDNet class order. This
backend takes full square tiles only. The engine and SDK are not bundled.

```powershell
uv run --locked --with tensorrt-cu12==11.5.0.63 python main.py artifacts/originals/Intersection_Merged.MP4 `
  --backend ednet-trt --device 0 `
  --model .experiments/ednet-tensorrt-cpp/models/ednet-medium-1280-fp32.engine `
  --start 120 --duration 10 --stride 6 --mode tiled --tile-size 1280 --image-size 1280 `
  --confidence 0.15 --track-high-confidence 0.35 --tracker fasttrack `
  --output-dir artifacts/l1/trt
```

For a PyTorch comparison use the same video and options, replacing the backend
with `ednet`, model with `.experiments/EDNet/pretrained/medium.pt`, and output
directory with a separate path. TensorRT failures stop the run rather than
silently switching runtimes. Both paths share ROI filtering, merging and tracking.

### Geo-trax vehicle branch

Geo-trax's aerial YOLOv8s model is available as an optional vehicle-only
backend. It is restricted to the model's four evaluated classes; EDNet remains
the baseline when people, bicycles, vans, and tricycles are required.

```powershell
uv run python main.py dataset/Intersection_Merged.MP4 `
  --backend geotrax `
  --model .experiments/GeoTrax/geotrax_hbb_yolov8s_1920_v1.pt `
  --start 120 --duration 10 --stride 6 `
  --mode tiled --tile-size 1920 --image-size 1920 `
  --confidence 0.25 --track-high-confidence 0.35 `
  --tracker fasttrack --output-dir artifacts/l1/geotrax
```

The full Geo-trax CLI is kept in a separate `.venv-geotrax` because its
geospatial and SAHI extras replace OpenCV and add a large dependency tree. This
prevents regressions in the primary environment. Native Geo-trax detection,
BoT-SORT, and Stabilo can be reproduced with:

```powershell
uv venv .venv-geotrax --python 3.12
uv pip install --python .venv-geotrax/Scripts/python.exe `
  --index https://download.pytorch.org/whl/cu128 `
  --index https://pypi.org/simple --index-strategy unsafe-best-match `
  "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" "geo-trax[sahi]==1.4.0"

.venv-geotrax/Scripts/geotrax.exe extract dataset/Intersection_Merged.MP4 `
  --model .experiments/GeoTrax/geotrax_hbb_yolov8s_1920_v1.pt `
  --classes 0 1 2 3 --conf 0.25 `
  --cut-frame-left 3596 --cut-frame-right 4495 --no-sahi `
  --output-folder artifacts/l2/geotrax_intersection_30s `
  --set ultralytics.device=0
```

SAHI was evaluated but is not enabled in the selected path: on the Intersection
test frame it increased raw detections from about 94 to 120 while reducing
throughput from 2.9 FPS to 0.3 FPS and adding questionable tiny-object boxes.
The existing ROI tiling already retains the useful sliced-inference behavior at
lower cost. SAM is not used because oriented masks do not improve the requested
coarse class, colour, or kinematic outputs.

## L2 Object Insight

Extract the embedded DJI telemetry and project the L1 ground-contact trajectories
into a local metric road plane:

```powershell
ffmpeg -i dataset/Intersection_Merged.MP4 -map 0:s:0 `
  artifacts/l2/telemetry/intersection.srt

uv run python -m video_intelligence.l2 `
  artifacts/submission/l1/intersection_30s/tracks.csv `
  artifacts/l2/telemetry/intersection.srt `
  --output-dir artifacts/l2/intersection_30s
```

The L2 run exports per-observation metric positions, velocity components, km/h,
acceleration, validity flags, and per-track summaries. Colour evidence is produced
with `scripts/extract_track_crops.py` followed by
`scripts/classify_track_colors.py`; both keep the source frame for auditability.

When Geo-trax/Stabilo homographies are available, they can be applied without
changing the EDNet detections or IDs:

```powershell
uv run python -m video_intelligence.l2 `
  artifacts/submission/l1/intersection_30s/tracks.csv `
  artifacts/l2/telemetry/intersection.srt `
  --stabilization-transforms `
    artifacts/l2/geotrax_intersection_30s/Intersection_Merged_vid_transf.txt `
  --output-dir artifacts/l2/intersection_30s_stabilized
```

This maps each track point into a fixed reference frame before applying the
reference DJI camera pose. Object latitude/longitude are exported in addition
to local East/North coordinates. A manually checked curb-to-curb width of about
17.5 m on Baner Road is recorded but not fitted until its endpoints are matched
to exact source pixels.

The regression comparison preserves all 14,022 L1 observations, 224 IDs,
classes, boxes, and validity flags. Long/stationary track counts remain 57/47;
the moving-track median speed change is 0.00 km/h, while acceleration noise
improves on 76 tracks and worsens on 32. The telemetry-only output remains under
`artifacts/l2/intersection_30s` as the audit baseline.

The one-time OSM snapshot covers both camera views because they observe the same
junction. Generate traffic-focused GeoJSON and validate absolute alignment with:

```powershell
uv run python -m scripts.summarize_osm `
  artifacts/l2/osm/radha_chowk.osm.json `
  --output-dir artifacts/l2/osm/context

uv run python -m scripts.validate_osm_alignment `
  artifacts/l2/intersection_30s_stabilized/kinematics.csv `
  artifacts/l2/osm/context/roads.geojson `
  --output artifacts/l2/osm/context/intersection_alignment.json
```

The current Intersection result places 7,973 vehicle observations a median
4.58 m from OSM primary/tertiary centerlines, with 84.0% within 15 m. OSM is
used for topology and alignment only, not as surveyed curb or speed ground truth.
Data attribution: OpenStreetMap contributors, ODbL 1.0.
