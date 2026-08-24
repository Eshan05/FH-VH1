# Level replay and method comparisons

Run at repo root in the project Python 3.12 environment. Use fresh output folders.

The level, pipeline and dashboard entry points stay at the root of
`video_intelligence/`. For a new method, start in the package that owns it:

- `tracking/`: tiled detection capture, association, motorcycle linking and labels.
- `analysis/`: L3 crossings and movements, L4 journeys and queue rules.
- `replay/`: L3 video, L4 exports, media encoding and crop evidence.
- `shared/`: profile loading, level inputs and road geometry. Profile JSON
  remains alongside the entry points so existing command paths still work.

## One tracking pass for L3 and L4

Use the original recording with its untrimmed DJI SRT, the ROI file, and
the trusted local EDNet-M 1280 FP32 engine and TensorRT runtime described
below. The SRT must include the camera reference even for a short window.
If needed, extract the subtitle stream once with
`rtk proxy ffmpeg -n -i artifacts/originals/Intersection_Merged.MP4 -map 0:s:0 -c:s srt artifacts/intersection.srt`
and set `$srt` to that file. The video command requires an explicit sample
count; 36 samples here span 7 seconds from first to last observation.

```powershell
$srt = "artifacts/l3/verified/intersection.srt"
$video = "artifacts/originals/Intersection_Merged.MP4"
rtk proxy python -m video_intelligence.pipeline --video $video --start-frame 10800 --samples 36 --telemetry $srt --output-dir artifacts/shared-demo
$cache = "artifacts/shared-demo/capture.npz"
rtk proxy python -m video_intelligence.pipeline --capture $cache --telemetry $srt --tracking linked --vehicle-labels tracker --output-dir artifacts/shared-control
rtk proxy python -m video_intelligence.pipeline --capture $cache --telemetry $srt --movement-method median --queue-method arrival --output-dir artifacts/shared-alternate
$k = "artifacts/shared-demo/kinematics.csv"
rtk proxy python -m scripts.compare_levels l3 $k --output-dir artifacts/shared-od
rtk proxy python -m scripts.compare_levels l4 $k --output-dir artifacts/shared-queues
```

Association, display, movement and queue methods are independently selectable.
The downstream defaults are `--movement-method endpoint --queue-method continuity`.
The shared pipeline uses the same method registries as the standalone runners.
All methods start from the same tiled L1 evidence. IDs are local to one capture.
Linking and kinematics are **offline**, not a real-time prediction.

| `--tracking` | How it uses the same proposals |
| --- | --- |
| `fasttrack` | Native L1 control, including its votes and box filtering. |
| `linked` | Previous default. Links motorcycle triples with at least one confident detection. Prefers confirmed riders, then the best-supported native ID on identical source boxes. |
| `recover` | Adds moving paths of unused car, van and tricycle proposals. |
| `anchored` | Allows those paths to include whole existing light-vehicle histories. |
| `sustained` | Supports weak middle observations between strong detections up to two seconds apart. |
| `reconciled` | Default. Also repairs an isolated ID inside a fully observed path. Continuous owners are protected. |

The motion linker needs 3840x2160 detections sampled at about 5 Hz.
Only a unique continuation agreeing at both ends can join across one or
two missed samples. No observations are interpolated. New paths receive
IDs above the existing range. The recovery passes never drop observations
from `linked`. They can change an ID where the measurements support a join.

`--vehicle-labels tracker` shows the tracking class. The default `compact`
uses exact-box competing scores, track motion and a calibrated box-size
proxy. For ambiguous car/rickshaw evidence the whole track displays as
`car`. This affects the L3 video and dashboard, not identity, kinematics,
the movement ledger or L4 queue classification. Do not reuse the size
bands with a new camera without checking the registration and calibration.

- `capture.npz` contains the original post-tile detections, L1 results
  including proposal ownership, per-frame registration and recording metadata.
  A replay needs no video, detector, Torch or GPU. `run.json` records the
  method, frame range, hashes and measured registration residuals.
- `tracks.csv` uses L1 coordinates. `detection_index` refers to the zero-based
  row in `capture.npz` detections. `detector_class_name` is the proposal's
  canonical class, `class_name` the tracker's, and `display_class` the one
  shown. `display_basis` explains the choice. `size_proxy_m`, when available,
  is a projected diagonal proxy, not measured vehicle length. These columns
  pass through to `kinematics.csv`. `transforms.txt` registers native pixels
  to the fixed reference. Live acquisition fits a background homography at
  half resolution outside the traffic ROI. Reject a fit with fewer than
  250 inliers or a median error above 1 native pixel on reserved features.
  This checks registration, not geolocation or absolute speed accuracy.
- `kinematics.csv` uses L2 telemetry, bottom-point projection and smoothing.
  The fixed pose is taken at the reference timestamp, not from a fabricated
  detection: sampling from frame 0 at stride 6 never visits frame 9890.
  `l3/` consumes valid speeds and applies its existing persistence rules.
  `l4/` transforms **raw centres** once for the calibrated road and queue
  models, retaining observations without valid speeds as blanks, not zeros.
  Neither level tracks the video again. L3 and L4 count different events.
- [Movement inspection and private replay](movement_replay.md) covers the
  qualifying-only inspector, synchronized video, per-observation queue decisions,
  and reproducing the six tracking methods from the private study inputs.
- The [rickshaw study](../.experiments/spatial-grounding/accuracy/rickshaw.md)
  compares all six methods, including two short fresh windows. The earlier
  [shared tracking check](../.experiments/spatial-grounding/accuracy/shared.md)
  records marked-frame results, raw window settings and video commands.
  It requires the local accuracy study and TrackEval; it is not a dependency
  of the package. It scores exported boxes, checks the native IDs and centres
  and verifies the same frame/ID keys and speed validity through the exports.

## Independent replays

These commands reproduce earlier inputs, including the historical 720p
registered baseline. They are not additional stages of the shared run.

```powershell
$k = "artifacts/l3/verified/pulse120/kinematics.csv"
$t = ".experiments/spatial-grounding/transfer-oblique/junction_full.jsonl"
rtk proxy python -m video_intelligence.l3 artifacts/originals/Intersection_Merged.MP4 $k --method endpoint --output artifacts/demo3/raw.mp4
rtk proxy python -m video_intelligence.l3_dashboard --analysis artifacts/demo3/l3_analysis.json artifacts/demo3/reference.jpg --output-dir artifacts/demo3/dashboard
rtk proxy python -m video_intelligence.l4 $t --method continuity --output-dir artifacts/demo4
rtk proxy python -m scripts.compare_levels l3 $k --methods endpoint median --output-dir artifacts/compare3
rtk proxy python -m scripts.compare_levels l4 $t --methods arrival continuity --output-dir artifacts/compare4
```

Omit --methods for all registered methods. Without --labels, the counts
describe output volume, not accuracy. L3 endpoint uses first and last points;
median uses three-point endpoint windows. L4 arrival tests slow pairs with
prior progress. Continuity extends an existing inbound group beyond its strip.
Comparisons reuse one input stream with independent state per method.
The timer covers L3 crossing analysis or L4 step calls, not loading or export.

## Per-run settings

Pass `--profile path/to/profile.json` to l3, l4, compare_levels or
visual_queue_check. The default is video_intelligence/baner.json. Start with
that file for the schema, not the calibration. Geometry paths resolve relative
to the profile. No profile or calibration is loaded at module import.

- L3Config: recording, display location, pixel centre and sector vectors,
  class persistence, slow speed and movement criteria. These feed the video,
  analytics and dashboard, including labels, projection size and thresholds.
- L4Config: recording, road geometry, region and band associations, direction
  and queue thresholds. Each named road has one inbound and one outbound
  quadrilateral. Region IDs and band keys are opaque. Set continue_to to the
  next road for straight queue spans or omit it to stop at the surveyed end.
  The first two polygon vertices are the start edge, the final two the end.
  This represents paired corridors around one junction, not arbitrary networks.
- Source frames advance by stride. For inputs without L2 speeds only,
  the legacy per-band speed estimate uses the closest
  whole number of ticks to one nominal second and divides by their actual
  duration. Switching bands or losing a track resets the speed window.

## Extending the analysis

- Add a callable `(capture) -> rows` to `tracking_methods.TRACKING`. Return
  the nine columns of `capture.native`: frame, xyxy, confidence, class ID,
  positive track ID and source row. Do not mutate the capture. A method
  cannot reuse a detection or emit the same ID twice on one tick.
- Add a callable `(tracks, capture, geometry) -> DataFrame` to
  `vehicle_labels.LABEL_METHODS`. Return only additional columns, including
  `display_class` and `display_basis`, with the original index. Keep any
  override consistent per ID. Neither registry needs edits to L1 or L2.
- Add a sector function `(points, config) -> (origin_index, destination_index)`
  to movements.MOVEMENT_METHODS. The ledger, evaluation and video use
  the same Crossing and selected Trajectory. L3Result holds compact frame
  summaries rather than per-frame DataFrames or growing event lists.
- Register `QueueMethod(MyTracker)` in queue_methods.QUEUE_METHODS. Its
  constructor accepts RoadGeometry. Each step receives a frame number and
  list of Observation values (including empty ticks), and returns a mapping
  of calibrated region keys to sets of current track IDs. An ID may belong
  to only one region per frame. Never share a mutable tracker between runs.
- For in-process use, pass geometry and a configured tracker to NetworkAnalysis.
  Call step(frame) for each registered_frames result, then finish() for completed
  journeys. l4_export handles CSV and GeoJSON independently. JSONL is read
  line by line; CSV must be frame-ordered and is read in chunks. Exact medians,
  distinct IDs and journey paths still need recording-dependent storage. An
  input error leaves no partially published L4 directory.

Inputs are JSON lines [frame, [[id, class, x, y], ...]] at stride 6, 30000/1001 fps,
registered to 1280x720 Intersection frame 9890. Do not use this calibration elsewhere.
intersection.json freezes the surveyed arms, road_strips T, pose longitude/latitude,
Earth radius and geometry_local.stream("I").lanes axes and rings. The map replay
uses this snapshot, not a fresh SRT fit. No experimental imports are required.

## Analytics and input contracts

```powershell
$registered = "artifacts/l3/verified/pulse330/kinematics.csv"
rtk proxy python -m video_intelligence.l3 $registered --output-dir artifacts/stats3
rtk proxy python -m video_intelligence.l4 $registered --output-dir artifacts/map4
rtk proxy python -m scripts.compare_levels l4 $registered --output-dir artifacts/compare4
rtk proxy python -m scripts.package_levels artifacts/levels.zip
```

L3 writes event and frame CSVs, a summary and l3_analysis.json without video decoding. This
is offline analysis: persistence and endpoint classification use future rows.
The separate video path uses the same metrics. Build the dashboard from
l3_analysis.json and a matching background, optionally adding --video with
a browser-compatible MP4. The legacy three-CSV dashboard invocation verifies
handoff hashes or replays the shared analysis for older bundles. L4 reads the adjacent
kinematics_summary.json for reference 9890, frame dimensions and transform
path (relative to that sidecar when `transforms_relative_to` is `summary`,
otherwise relative to the repo root for older runs). L1 track CSVs require explicit
`--transforms path/to/transforms.txt`: supply only 3840x2160 Intersection
frame-to-9890 matrices, one comma-separated frame number and nine row-major
coefficients per row. Explicit paths override sidecar lookup; their reference
is a caller guarantee. Both paths transform raw box centres, not ground points.
Missing observation ticks stay empty. L4 uses all detections irrespective of
L2 speed validity. The short pulse330 clip is an adapter smoke test, not a
replacement for the long registered replay.

baner.json defines the recording, fixed cadence, L3 sectors and thresholds;
intersection.json supplies the paired L4 geometry. They are one calibration,
not portable camera settings. Comparisons save method-only wall time (not
end-to-end FPS), input hash and scene settings in run.json. Repeat runs count
additional contiguous queue memberships for the same arm and ID; these can
include real departures and returns and are not accuracy measurements.

## Replay archive and scoring

The source ZIP discovers package Python modules, level tests and the default
profile's geometry. It also includes historical tracker and calibration scripts
for inspection. `--shared-replay` opts into the private 4K study inputs.
This is separate from `--replay`, which is the older map and L2 regression.
Use the private replay variant below to include both L2 clips, the registration
matrices and the full registered tracking stream. Do not redistribute recordings
or derived data without permission. Extract into an empty directory, then run
the remaining commands there in the project environment.

```powershell
rtk proxy python -m scripts.package_levels levels.zip --replay
rtk proxy python -m unittest discover -s tests -p "test_level*.py"
$t = ".experiments/spatial-grounding/transfer-oblique/junction_full.jsonl"
rtk proxy python -m scripts.compare_levels l4 $t --labels configs/l4_boundary.json --output-dir scored
rtk proxy python -m video_intelligence.l4 $t --output-dir map
rtk proxy python -m video_intelligence.l3 artifacts/l3/verified/pulse120/kinematics.csv --output-dir stats
```

The archive manifest hashes each input. Comparison run.json binds the source,
profile, geometry, labels and applicable transforms to the run. Labels are JSON
with level, source_sha256 and cases. Each case has track_id and boolean expected,
plus origin/destination for L3 or frame/arm for L4. Only labelled decisions count.
The seven L4 cases are a known regression, not a held-out accuracy estimate.
The additional L3 review contains six exploratory pulse120 vehicle decisions.

The L3 single-event contract selects the longest uninterrupted piece per ID
(earliest on ties), so a shorter crossing may be missed. L4's legacy speed
fallback requires a full same-band interval. It never fills invalid L2 speeds.

## Historical 720p Intersection replay

Use package_levels --gpu for a private local ZIP with the trusted GTX 1650
engine, runtime fingerprint and six visual review images. Do not distribute it.
Supply the original video separately, and use the compatible Python environment
and TensorRT cu12 11.5.0.63. From an extracted root:

```powershell
$root = Read-Host "Path to the FH-VH1 checkout containing the private video and runtime"
rtk proxy python -m scripts.raw_intersection --video "$root/artifacts/originals/Intersection_Merged.MP4" --runtime "$root/.experiments/ednet-tensorrt-cpp/python-packages" --output-dir gpu
rtk proxy python -m video_intelligence.l4 gpu/junction_full.jsonl --output-dir map
rtk proxy python -m scripts.visual_queue_check gpu/junction_full.jsonl --images .experiments/spatial-grounding/transfer-oblique/junction --output-dir review
rtk proxy python -m scripts.compare_levels l3 artifacts/l3/verified/pulse120/kinematics.csv --labels configs/l3_visual_review.json --output-dir od
```

Compare raw.json video, engine and tracks hashes with configs/raw_intersection.json.
Registration rows are frame, inlier count and median reserved-feature error (px).
This regenerates L4 observations via registration, JPEG quality 92, EDNet and
FastTrack; not model training or the separate L2 clips.

Visual review: registered frames 60 ticks apart, no overlays during annotation.
Match later-frame marks one-to-one within 14 px before testing any-arm queue
membership. Unmatched positives count as misses. Green = queued, blue = negative,
red X = continuity error. These selected cases do not measure population precision,
arm assignment or generalization to new recordings. Do not tune on them.

## Earlier experiments

- [Tracker comparison](../.experiments/tracking/README.md): cached FastTrack,
  BoT-SORT, OC-SORT, Deep OC-SORT, StrongSORT++ (StrongSORT + AFLink + GSI).
  Separate offline harness; not five interchangeable real-time L1 options.
- [Calibration and queue trials](../.experiments/spatial-grounding/transfer-oblique/README.md):
  QueueStream variants, CausalLine, occupancy, motion and transfer experiments.
- [Map video and frozen results](../.experiments/spatial-grounding/transfer-oblique/integrated/README.md).
  The experiment movie renderer remains separate from the package map exporter.
- [L3 approach analysis](l3_approach.md). Existing dashboard generation:
  scripts/replay_l3.ps1. Legacy module commands still forward to the package.
