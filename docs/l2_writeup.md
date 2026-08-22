# L2: Object-Level Insight from Telemetry-Grounded Drone Tracks

## Submission Artifacts

The 30-second evidence video and reproducible code archive are provided in the
corresponding portal fields.

## What I Built

This level extends the persistent IDs from Level 1 into per-object records. Each
eligible track carries its road-user class, a confidence-voted colour when the
pixels support one, a metric ground-plane trajectory, instantaneous speed in
km/h, and signed acceleration in m/s^2.

The implementation deliberately uses the supplied drone telemetry instead of
asking a vision-language model to guess physical motion from pixels. GPS,
relative altitude, focal length, digital zoom, and gimbal yaw/pitch/roll are
read from the video's subtitle stream and time-aligned to every track. For the
Intersection view, Geo-trax Stabilo homographies additionally remove residual
frame-to-frame image motion before metric projection.

## Pipeline

`L1 track -> Stabilo frame registration -> telemetry camera ray -> road-plane point -> robust smoothing -> velocity/acceleration`

`L1 track -> clearest full-resolution crops -> per-crop colour -> confidence-weighted track vote`

1. **Persistent object identity:** the Level 1 FastTrack ID remains the primary
   key across boxes, class labels, crop evidence, colour, trajectory, and
   kinematics.
2. **Coarse classification:** the aerial detector provides person, bicycle,
   motorcycle, tricycle, car, van, truck, and bus. Confidence-weighted voting
   suppresses per-frame class flicker.
3. **Track-level colour:** for cars, vans, trucks, and buses, the largest sharp
   full-resolution crops are retained. Tight central object pixels are grouped
   into white, black/dark gray, silver/gray, red, orange/brown, yellow, green,
   and blue. Multiple crops vote by visible area and detector confidence.
4. **Occlusion-aware abstention:** colour is reported as unknown when surrounding
   foliage or occlusion explains the apparent colour. Motorcycles and people do
   not receive forced colour labels because their visible regions are too small.
5. **Image stabilization:** Geo-trax Stabilo estimates ORB-based frame-to-reference
   homographies. Only these transforms are consumed; the selected EDNet detections,
   FastTrack IDs, boxes, and class votes remain unchanged.
6. **Metric projection:** each bounding box's bottom-center ground-contact point
   is converted into a camera ray. The ray uses the telemetry focal length and
   gimbal pose and is intersected with the local road plane.
7. **Stable derivatives:** metric positions receive a temporal median filter and
   Savitzky-Golay smoothing before centered derivatives produce east/north
   velocity, speed, acceleration vectors, and signed acceleration.

## Metric Geometry

The telemetry reports a 24 mm focal length, digital zoom 1.0, approximately
70.5 m relative altitude, and per-frame gimbal orientation. Interpreting the
24 mm value as a 35 mm-equivalent focal length gives:

`focal_pixels = frame_width * focal_mm / 36`

For pixel ground point `(u, v)`, the normalized camera ray is rotated into a
local East-North-Up frame using gimbal yaw, pitch, and roll. With camera height
`h` and downward ray component `r_z`, road-plane intersection uses:

`ground_point = camera_position + (-h / r_z) * world_ray`

Drone GPS and attitude samples are median-filtered before projection. On the
Intersection clip, tracked image points are first mapped into source frame 3596;
the camera ray then uses that frame's telemetry pose. This avoids counting the
same camera motion twice. Against a one-time OpenStreetMap snapshot, 7,973 valid
vehicle observations lie a median 4.58 m from mapped primary/tertiary road
centerlines; 84.0% are within 15 m. This checks geospatial alignment, not speed
ground truth. A map-ruler road width of approximately 17.5 m is recorded but is
not used as calibration until its two curb endpoints are registered to exact
source pixels.

## Results on Continuous Footage

Both views use the same 30 continuous source seconds and 150 analyzed frames as
Level 1.

| View | Tracks | Valid obs. | Long tracks (>=100 obs.) | Stationary long tracks | Walking median | Vehicle median | Median p95 accel. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intersection | 224 | 13,649 | 57 | 47 | 3.09 km/h | 13.97 km/h | 0.81 m/s^2 |
| Multi Road | 452 | 26,108 | 113 | 17 | 3.39 km/h | 14.99 km/h | 2.12 m/s^2 |

The physical sanity checks are internally consistent: parked vehicles resolve
to approximately zero speed after stabilization, walking tracks cluster around
3-4 km/h, and moving urban road users in this clip are mostly in the 10-30 km/h
range. These are geometry-derived estimates, not claims against surveyed speed
ground truth.

### Regression gate

The pre-Geo telemetry projection is retained as a baseline and was compared
against the stabilized run on identical input rows. All 14,022 L1 observations,
224 IDs, boxes, classes, confidences, and 13,649 validity decisions are exactly
preserved. The same 57 long tracks and 47 stationary long tracks remain. Across
moving tracks, the median speed change is 0.00 km/h and the median absolute
change is 0.19 km/h. Acceleration noise improves on 76 tracks and worsens on 32,
with a median track p95 change of -0.031 m/s^2.

### Colour evidence

The Intersection demonstration retained 128 full-resolution evidence crops from
43 sufficiently visible car, van, truck, and bus tracks. Track-level output was
22 silver/gray, 17 white, 2 red, 1 black/dark gray, and 1 unknown due to foliage
occlusion. The unknown result is intentional: abstention is preferable to a
confident false colour.

### Deliberate scope

SAHI and SAM were benchmarked but are not active in the selected route. SAHI
raised the one-frame tiny-object count while reducing throughput from about
2.9 FPS to 0.3 FPS and introduced questionable boxes. SAM masks did not improve
the requested coarse class, colour, or kinematic evidence. Plate OCR is omitted:
the top-down plate characters occupy only a few source pixels, so a reading would
be invented detail rather than evidence.

## Evidence Video

The video draws thin boxes for additional persistent road users while reserving
labels and trails for 24 stable tracks, including six motorcycles. Each label
shows compact ID, class and supported colour, instantaneous km/h, and signed
m/s^2. The trail is the pixel-space evidence for the corresponding metric
trajectory. Stationary vehicles and walking people are intentionally included
alongside moving vehicles as visible scale checks.

## Reproduction

```powershell
ffmpeg -i dataset/Intersection_Merged.MP4 -map 0:s:0 `
  artifacts/l2/telemetry/intersection.srt

.venv-geotrax/Scripts/geotrax.exe extract dataset/Intersection_Merged.MP4 `
  --model .experiments/GeoTrax/geotrax_hbb_yolov8s_1920_v1.pt `
  --classes 0 1 2 3 --conf 0.25 `
  --cut-frame-left 3596 --cut-frame-right 4495 --no-sahi `
  --output-folder artifacts/l2/geotrax_intersection_30s `
  --set ultralytics.device=0

uv run python -m video_intelligence.l2 `
  artifacts/submission/l1/intersection_30s/tracks.csv `
  artifacts/l2/telemetry/intersection.srt `
  --stabilization-transforms `
    artifacts/l2/geotrax_intersection_30s/Intersection_Merged_vid_transf.txt `
  --output-dir artifacts/l2/intersection_30s_stabilized

uv run python scripts/extract_track_crops.py `
  dataset/Intersection_Merged.MP4 `
  artifacts/submission/l1/intersection_30s/tracks.csv `
  --output-dir artifacts/l2/intersection_30s/track_crops

uv run python scripts/classify_track_colors.py `
  artifacts/l2/intersection_30s/track_crops/crop_index.csv `
  --output-dir artifacts/l2/intersection_30s/attributes
```

## Outputs

- `kinematics.csv`: per-observation local East/North and object latitude/longitude,
  velocity components, km/h, acceleration components, signed acceleration, and
  validity flag.
- `kinematic_track_summaries.csv`: per-ID duration, distance, median/p95/max
  speed, and acceleration summaries.
- `track_attributes.csv`: stable class, track-level colour, confidence, and
  evidence frames.
- `crop_index.csv`: traceability from every attribute back to its full-resolution
  source crop.
- `l2_demo_submission.mp4`: continuous H.264 evidence video.

## Limitations

- The 24 mm telemetry value is treated as 35 mm equivalent and the road is
  modeled as locally flat. Stabilo corrects relative frame motion; OSM and the
  17.5 m map-ruler reference are not surveyed ground-control calibration.
- The oblique Multi Road view is more sensitive to small pitch and ground-point
  errors than the near top-down Intersection view.
- Colour estimation is intentionally limited to sufficiently large vehicles and
  can abstain under foliage, shadows, or severe occlusion.
- Kinematics inherit any remaining ID switch or box-ground-point error from
  Level 1. Implausible projections are flagged rather than silently reported.

## Model and Method Attribution

- EDNet: <https://github.com/zsniko/EDNet>
- Geo-trax 1.4.0 and Stabilo: <https://github.com/rfonod/geo-trax>
- Ultralytics tracking implementation: <https://github.com/ultralytics/ultralytics>
- Savitzky-Golay filtering: SciPy signal processing implementation
- OpenStreetMap road context: <https://www.openstreetmap.org/copyright>
