# Inspect a shared Intersection run

Use a new output directory. Run at the project root with the project Python
3.12 environment active. The Windows machine also has the interpreter at
`artifacts/pybench/env-3.12/Scripts/python.exe`. See [level methods](level_methods.md)
for raw acquisition, registration, and the four independent method selectors.

## Replay and inspector

Example: a 24-second sample with 27 qualifying movements. The first command
uses a saved capture and needs neither the original video nor a GPU. The next
three commands use the original to make a private, browser-compatible replay.

```powershell
$srt = "artifacts/l3/verified/intersection.srt"
$capture = "artifacts/tricycle-study/confirmed/275/capture.npz"
$video = "artifacts/originals/Intersection_Merged.MP4"
$run = "artifacts/movement-review"
rtk proxy python -m video_intelligence.pipeline --capture $capture --telemetry $srt --output-dir $run
$method = (Get-Content "$run/run.json" -Raw | ConvertFrom-Json).movement_method
rtk proxy python -m video_intelligence.l3 $video "$run/kinematics.csv" --method $method --width 1280 --output "$run/media/raw.mp4"
rtk proxy ffmpeg -v error -n -i "$run/media/raw.mp4" -an -c:v libx264 -preset veryfast -crf 16 -g 5 -pix_fmt yuv420p -movflags +faststart "$run/media/pulse.mp4"
rtk proxy python -m video_intelligence.l3_dashboard --analysis "$run/l3/l3_analysis.json" "$run/media/reference.jpg" --video "$run/media/pulse.mp4" --source-video $video --output-dir "$run/dashboard"
```

Open `dashboard/index.html` directly. Use the shared **l3/** handoff, not
the renderer's **media/** handoff: only the shared run knows the L4 decisions.
Keep the renderer sidecar beside the MP4 so the builder can reject mismatched
kinematics and ledgers. Use the same profile for analysis and rendering.

- Flow paths, track buttons and ledger IDs inspect only the contiguous piece
  that qualified. The slider visits measured observations, not interpolated
  positions. The dashed section is the later portion of the same piece.
  The detector, tracker, display policy and speed describe the selected sample;
  the median refers to that piece. A displayed car can be an ambiguity fallback.
- The ledger row or timestamp pauses at the completion. Time is the source
  clock, not a seek offset. Replay uses one encoded frame per metrics row,
  including when playback FPS changes. Do not trim, duplicate frames or use
  variable frame rates. Simultaneous completions get separate trails and
  labels; RECENT keeps the previous four ticks visible without counting again.
- `--source-video` saves a clean JPEG once per source frame used by qualifying
  movements. Omit it to use the reference image without a vehicle crop.
  Omit `--video` for a static inspector. Older handoffs without samples cannot
  supply per-observation evidence. Standalone L3 has no queue result.

The static template includes built JavaScript. After editing TypeScript run
`rtk proxy pnpm dlx typescript@7 -p dashboard/l3` and rebuild the dashboard.
Optional headless browser check (Node, Chrome and Playwright Core):
`rtk proxy node scripts/check_level_dashboard.mjs "$run/dashboard" <playwright-core-directory> "$run/screens"`.
No server or account is needed. Keep dashboards containing footage private.

## Queue evidence

`l4/queue_decisions.csv` uses the same source frame and local ID keys as
`bindings.csv`, including observations with no valid L2 speed. A nonempty
`queue` is the actual assigned region. The other columns record the gates
at that tick, not a second classification:

- `arrival`: class, surveyed strip, history, forward/net progress, normalized
  motion, neighbouring slow pair and warm-up. Arrival includes larger motor
  vehicles. A display override does not change this test.
- `extension`: continuity's inbound history, entry motion, region, speed and
  cross-boundary pairing. A pair only extends a group already established on
  that approach. Either branch can explain membership. Blank means this
  method did not supply a trace for that branch, not a negative measurement.

An empty queue field means not flagged, not necessarily moving. The slow
threshold here is **not** L3's km/h threshold. In the three independent
queue windows the 45 marked decisions include 12/19 positives and no false
flags on 23 matched negatives (three negative marks are unmatched). All
seven missed positives were tracked outside the arrival strips. Six lacked
active inbound history; the other exceeded the extension's slow threshold.
These are selected regression cases, not scene-wide accuracy.

## Rebuild the labelled checks

The source archive includes the package, profiles, study and scoring code,
labels, dashboard source and runtime, checks and engine preparation scripts.
It does **not** include the original footage, detector weights, captures,
telemetry, Python environment or TensorRT SDK. The private archive below
adds the frozen detector proposals, registration and baseline tables, map
inputs, TrackEval 1.3.0 and license, SRT and six capture files. Add
`--replay` for the separate historical map and L2 regression fixtures.
The manifest hashes each file. Do not distribute private archives.

```powershell
rtk proxy python -m scripts.package_levels artifacts/shared-private.zip --shared-replay
rtk proxy python -m zipfile -e artifacts/shared-private.zip artifacts/shared-check
```

From the **extracted root**, in the same Python environment:

```powershell
$srt = "artifacts/l3/verified/intersection.srt"
$a = ".experiments/spatial-grounding/accuracy"
$base = "artifacts/tracking-parity/integrated"
$t = "artifacts/tricycle-study"
rtk proxy python -B -E -s "$a/shared_tracking.py" --telemetry $srt --output-dir "$base/labelled"
rtk proxy python -B -E -s "$a/rickshaw_study.py" --fresh "$t/fresh-control/capture.npz" --mixed "$t/mixed-control/capture.npz" --telemetry $srt --output-dir scored
foreach ($w in "review-5490","review-9672","queue-east") {
  rtk proxy python -B -E -s -m video_intelligence.pipeline --capture "$base/$w/capture.npz" --telemetry $srt --output-dir "queues/$w"
}
rtk proxy python -B -E -s -m scripts.visual_queue_check queues/review-5490/kinematics.csv --window queues/review-9672/kinematics.csv --window queues/queue-east/kinematics.csv --output-dir queues/result
rtk proxy python -B -E -s -m scripts.check_level_replay scored
rtk proxy python -B -E -s -m scripts.check_level_replay queues
rtk proxy python -B -E -s -m unittest discover -s tests -p "test_level*.py"
```

The first runner checks native ID and centre parity. The second rebuilds
six additional windows from proposals, includes the late and two fresh
captures, and scores the actual exports. Compare `scored/summary.json`,
`observations.csv` and the per-method tracking tables with the
[study](../.experiments/spatial-grounding/accuracy/rickshaw.md); wall times
are not expected to match. For a visual replay use `scored/275` as the
run and supply the original separately. The optional historical boundary
test skips when its registered stream is absent.

The replay checks verify the run hashes, movement ledger, sample positions,
labels, speed, clocks and queue joins. For a before/after check add
`--baseline <project>/artifacts/tricycle-study/confirmed` for `scored`, or
`--baseline <project>/artifacts/tricycle-study/queues` for `queues`.
This requires identical window sets and compares nine original output
files per window byte for byte. With the default methods these 15 windows
contain 56 qualifying movements and 3,042 inspected samples. None of those
samples was queued; the 673 flagged observations are in the separate L4
export, not additional crossings. These counts are observations, not people
or distinct vehicles.

The local verification used Python 3.12.13, NumPy 2.5.2, pandas 3.0.5,
SciPy 1.18.1, OpenCV 5.0.0.93, Torch 2.11.0+cu128, Ultralytics 8.4.126,
FFmpeg 8.1.1 and TypeScript 7.1.2. TrackEval's optional BURST adapter is not
needed for HOTA, Identity or CLEAR. To check acquisition, use the original
Intersection recording and trusted FP32 engine matching
[the fingerprints](../configs/raw_intersection.json), the local TensorRT
11.5.0.63 runtime and the packaged ROI. Run the video command in
[level methods](level_methods.md) with `--samples 25` at source frames 9300
and 4770 separately. Compare each `run.json` and capture with the corresponding
`scored/` window. This does not verify a new engine build, a different
camera, absolute speed accuracy or the full recording.
