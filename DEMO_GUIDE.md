# Five-Minute Repository Demo Guide

## FH-VH1: unified Intersection review

1. Open [the full local replay](artifacts/intersection-full/unified/index.html)
   or [watch the short tour](artifacts/intersection-full/unified-check/demo.mp4).
   The full recording is continuous. The tour changes the source clock between excerpts.
2. At 05:28.73, inspect car #2306. Compare the same ID, box, movement and
   queue in both views. Play its movement, or open the evidence for the
   native crops, detector vote and road assignment.
3. In Traffic, compare the camera sectors and the smaller set of map journeys.
   Pick a route to see its recorded paths, then a movement to see its completion.
   In Roads select a band; in Queues jump to the longest observed centre span.
4. [Rebuild and interpretation notes](docs/network_replay.md). The recording is
   offline; neither lane assignments nor queue lengths are surveyed ground truth.

## Earlier L3 demo (separate windows)

1. Play [Intersection Pulse](artifacts/l3/verified/intersection-pulse.mp4). At 10s the
   source jumps from around 130s to 330s. IDs and counters restart. This is offline
   playback of saved TensorRT tracks, not live inference.
2. Open [120s dashboard](artifacts/l3/verified/pulse120/dashboard/index.html)
   in a browser. Select Evidence, then van #132. Its path runs from Baner W to
   Baner E. The dot marks the last observation, not a surveyed exit gate.
3. Open [330s dashboard](artifacts/l3/verified/pulse330/dashboard/index.html).
   Compare Occupancy: median moving motor vehicles per frame rose from 12 to 59.
   The windows differ in duration and stabilization. Do not compare raw traversal
   totals as rates, infer a dominant turn, or label slow vehicles a signal queue.
4. Speed is estimated from DJI geometry, with existing Stabilo transforms only
   for the second sample. Flow uses image sectors and the most frequent class
   per track; pedestrians changing sectors are not verified crosswalk events.
   Replay shows per-frame values; the KPI strip summarizes the entire clip.

Run `rtk powershell -NoProfile -File scripts/replay_l3.ps1 -Root artifacts/l3/another-run`
from the project root with an unused output path. Requires FFmpeg with libx264,
pnpm, uv, the original Intersection MP4 under artifacts/originals, saved tracks
under artifacts/pybench/{trtIntersection120,reuse/Intersection330-full}, and the
read-only transform file named in the script. These inputs are local, not bundled.
The HTML under dashboard/l3 is a template; open generated dashboards instead.

## Historical hackathon walkthrough (not current checkout paths or verified claims)

This is a technical walkthrough, not a line-by-line code review. Show the evidence trail:

`dataset -> benchmarks -> selected pipeline -> outputs -> limitations`

## Before the Call

Open these in this order and keep them ready:

1. Repository root in VS Code Explorer.
2. `artifacts/l1/detector_benchmark/ednet_m_tiled_1280_c025/preview.jpg`
3. `artifacts/submission/l1/intersection_30s/submission.mp4`
4. `artifacts/submission/l1/multi_road_30s/submission.mp4`
5. `video_intelligence/l1.py` at line 139.
6. `artifacts/submission/l2/l2-intersection-30s-all-labels.mp4`
7. `video_intelligence/l2.py` at line 102.
8. `artifacts/l3/intersection_pulse_30s/l3_demo_raw.mp4`
9. `artifacts/l3/traffic_window_scan/samples.csv`

Do not spend demo time opening virtual environments, model weights, raw crop folders,
or hundreds of generated CSV rows.

## 0:00-0:35 - Repository Map

Show the root folders and say:

> The two 4K inputs are under `dataset`. Model experiments are isolated under
> `.experiments`. `configs` contains scene configuration such as the road ROI.
> The reusable Level 1 and Level 2 implementation is under `video_intelligence`.
> `scripts` contains benchmarks, rendering and packaging tools. `artifacts` contains
> every intermediate result and final submission asset, while `docs` contains the
> write-ups and `tests` checks the metric projection logic.

Folder meanings:

| Path | Plain-English meaning |
| --- | --- |
| `dataset/` | Original 4K source videos. Never modified. |
| `.experiments/` | External research implementations and downloaded weights. |
| `configs/` | Scene-specific road regions, kept separate from model code. |
| `video_intelligence/` | The actual reusable L1/L2 pipeline. |
| `scripts/` | Experiments, auditing, rendering, PDFs and ZIP packaging. |
| `artifacts/l1/` | Detector, tracker, tiling and ROI experiments. |
| `artifacts/l2/` | Telemetry, colour, geometry and stabilization evidence. |
| `artifacts/l3/` | Aggregate traffic analytics and high-traffic window scan. |
| `artifacts/submission/` | Curated files intended for upload. |

## 0:35-1:25 - Benchmarks and Selection

Open the EDNet preview, then briefly expand `artifacts/l1/detector_benchmark`.

Say:

> I did not choose a detector from reputation alone. I tested general YOLO models,
> RF-DETR, three EDNet sizes and Geo-trax's aerial detector. There is no hand-labelled
> ground truth for these exact clips, so raw detection count is not an accuracy score.
> I compared recall on small road users, obvious false positives, temporal stability,
> and runtime on the target GTX 1650.
>
> EDNet-M with aerial weights and 1280-pixel tiles gave the best quality-cost balance.
> On the reference frame it retained 133 road-user detections in about 2.9 seconds.
> EDNet-L found only nine more but took about 4.3 seconds, so Medium was selected.
> RF-DETR returned 615 raw boxes, but visual review showed that a high raw count was not
> trustworthy. That is why the decision is based on inspected evidence, not one number.

Expand `artifacts/l1/tracker_benchmark` and say:

> I also compared ByteTrack, BoT-SORT, OC-SORT, Deep OC-SORT, TrackTrack and FastTrack
> on the same short sequence. FastTrack retained the most useful observations with less
> identity fragmentation and handled temporary overlap well without the cost of ReID.

Do not open every benchmark video. The folder is proof that the alternatives were run.

## 1:25-2:10 - Three L1 Code Landmarks

In `video_intelligence/l1.py`, use Go to Line rather than scrolling.

### Line 139: tiled inference

> `tile_starts` determines the overlapping 1280-pixel views. The purpose is to avoid
> shrinking a motorcycle into a few pixels when a 4K frame is resized for inference.

### Line 163 and line 184: road ROI

> The ROI polygons are loaded from JSON rather than hard-coded into the detector.
> `filter_to_roi` keeps detections whose ground-contact centre lies on a relevant road
> region, suppressing many building and balcony false positives.

### Line 529: complete run

> `run` is the orchestration point: open the video, load the selected detector and
> tracker, process the chosen frames, write the annotated MP4, and export both the
> observation-level and track-level CSV evidence.

Python translation:

- `def` declares a function.
- `class` defines a data structure or implementation.
- `args` contains command-line configuration.
- A NumPy array is the box/geometry equivalent of a typed numeric array.
- A pandas DataFrame is an in-memory table that becomes a CSV.

## 2:10-3:00 - Level 1 Visual Result

Play the Intersection submission video and say:

> The box shows detection, the label shows the stable class and ID, and the trail shows
> association through time. Trails are also an audit tool: an ID switch or a false box
> becomes visible instead of being hidden by an aggregate count.

Switch briefly to Multi-road:

> This view is harder because objects occupy fewer pixels and several roads appear at
> different scales. The same core detector, tiling and tracking pipeline is used here.

## 3:00-4:05 - Level 2 Code and Result

Open `video_intelligence/l2.py`.

### Line 102: stabilize points

> Geo-trax Stabilo supplies frame-to-reference homographies. I use only its camera-motion
> correction while preserving the selected EDNet boxes, classes and FastTrack IDs.

### Line 147: metric projection

> Each track's bottom-centre is treated as an approximate road-contact point. DJI SRT
> telemetry supplies position, relative altitude, gimbal angles, focal length and zoom.
> The code casts a camera ray onto a locally flat road plane.

### Line 289: kinematics

> Metric positions are robustly smoothed before velocity and acceleration are derived.
> Both local metres and estimated latitude/longitude remain in the output for auditing.

Play `l2-intersection-30s-all-labels.mp4` and say:

> Level 2 adds coarse road-user class, track-level colour where visual evidence is strong,
> speed, acceleration and location. I intentionally excluded make/model and plate OCR:
> the available pixels do not support a reliable claim. These speeds are engineering
> estimates, not surveyed or enforcement-grade measurements.

## 4:05-4:45 - Level 3 Approach

Play `artifacts/l3/intersection_pulse_30s/l3_demo_raw.mp4`.

> Level 3 converts persistent trajectories into movement-level evidence: origin and
> destination arms, turning counts, modal split, speed profile, and slow or stopped
> occupancy. Every aggregate retains its contributing track IDs and trajectories.

Open `artifacts/l3/traffic_window_scan/samples.csv` and point at rows 120-140 and
330-350:

> I sparse-scanned the full video with the selected detector rather than choosing a
> convenient clip. The 330-to-360-second window averages about 130 motor vehicles per
> sampled frame versus about 86 in the earlier 120-to-150-second window, so it is a
> substantially stronger congestion stress test for the final L3 dashboard.

## 4:45-5:00 - Close

> The important result is not a single model. It is an evidence-preserving path from
> 4K pixels, to stable road-user identities, to metric object insight, and finally to
> explainable intersection aggregates. I also retained failed and rejected experiments,
> so the final choices are reproducible rather than retrospective claims.

## Accuracy Guardrails

Say these precisely:

- **Best among the tested methods**, not “the objectively best detector.”
- **Visually inspected engineering benchmark**, not “ground-truth accuracy benchmark.”
- **Estimated speed**, not “verified speed.”
- **Slow/stopped occupancy**, not “queue length,” until parked vehicles are separated.
- **Approximate geolocation**, not lane-survey precision.
- **Coarse classification**, not make/model recognition.

## If Asked Who Wrote the Code

Use the answer appropriate to the event's AI policy, without pretending:

> I designed and iterated the system with AI-assisted implementation. I made the product
> and evaluation decisions by inspecting the videos, comparing the artifacts, rejecting
> regressions, and keeping the complete experiment trail. I can explain the data flow and
> assumptions, while the repository provides the exact implementation.

## Likely Technical Questions

**Why EDNet instead of YOLO?**

EDNet's aerial-domain training gave better visually useful small-road-user recall on these
clips. Medium was selected over Large because the small recall gain did not justify the
roughly 49% slower reference-frame inference.

**Why tiles?**

Tiles preserve native object pixels. Full-frame resizing is faster but erases detail on
motorcycles and distant vehicles.

**How do you prevent duplicate detections between tiles?**

Overlapping tiles have unique ownership regions, followed by class-aware suppression where
needed. A detection is assigned once based on its centre.

**Why FastTrack?**

It was the best quality-cost choice in the inspected comparison: good observation retention,
less track fragmentation, explicit occlusion handling, and no expensive appearance model.

**Are the speeds accurate?**

They are telemetry-grounded estimates using camera geometry and stabilization. They are
more defensible than a fixed pixel scale, but still depend on flat-road and camera metadata
assumptions and have not been validated against surveyed ground truth.

**Why no SAM or SAHI in the final path?**

SAM masks did not materially improve the requested coarse attributes or kinematics. SAHI
raised raw small-object recall but reduced tested throughput from about 2.9 FPS to 0.3 FPS
and introduced questionable tiny boxes. The selected tiling already captures much of its
useful behavior at lower cost.
