# FH-VH1 L4: calibration research and baseline

Start with Intersection. Do not use the Multi Road highway as a lane-level
reference until it has its own control and validation. Neither scene has an
identified set of independent world-coordinate checkpoints in this checkout.

## Initial test

From FH-VH1, with the original MP4s and artifacts/l3/verified/intersection.srt:

```powershell
rtk proxy ffmpeg -v error -n -i artifacts/originals/Multi_Road_Merged.MP4 -map 0:s:0 .experiments/spatial-grounding/multi.srt
rtk proxy artifacts/pybench/env-3.12/Scripts/python.exe .experiments/spatial-grounding/sensitivity.py
```

Skip extraction if the SRT is already present. Use fresh output paths on rerun:
the CSV is written directly and FFmpeg refuses to overwrite the movie.

The L2 telemetry-only projection is evaluated on source frames 3596..3740,
step 6, at three fixed image positions per view. probes.csv holds the 150
samples. The replay is sensitivity.mp4. Displace one coordinate at a time:
one source pixel down, or pitch +0.1 degree. Median horizontal ground shifts
in metres (A/B/C, near to far):

| View | Pixel | Pitch |
|---|---|---|
| Intersection | 0.029 / 0.033 / 0.049 | 0.134 / 0.149 / 0.249 |
| Multi Road | 0.077 / 0.209 / 1.338 | 0.375 / 0.939 / 6.275 |

These are hypothetical perturbations, not accuracy estimates. Assume the L2
flat plane, equivalent focal length and height model. No stabilization, vehicle
detections or external map required. Probes are not fixed world coordinates.

## Evaluation order

1. Freeze independent checkpoints before fitting. Select stable paint ends,
   curb corners or other road-surface points throughout each view; avoid roofs,
   poles and vehicles. Record source date, CRS, pixel coordinates, ground
   coordinates and reference uncertainty. Separate fitting and check points by
   physical landmark, not by frame. An unreferenced image only tests stability.
2. Compare current telemetry rays with a robust planar transform on distributed
   controls. Estimate once on a reference frame and register other frames to it.
   Keep the highway separate if grade differs. Test withheld features near and
   far. See [road-geometry calibration preprint](https://arxiv.org/abs/2605.11900)
   and [USGS calibration guidance](https://pubs.usgs.gov/publication/ofr20231033/full).
3. Independently test a map-based correction using static road boundaries and
   junction geometry, not snapping vehicles onto centrelines. See [road-network
   alignment](https://www.mdpi.com/2072-4292/16/3/482). A road graph alone does
   not give surveyed lane boundaries. Keep the same independent checks.
4. Report median, 95th percentile and worst horizontal error in metres, signed
   lateral bias, invalid fraction and stationary landmark drift per view and
   distance band. Use several five-second windows across time and show paired
   footage and ground plots before adopting a method. Do not infer accuracy
   from road-centre distance, agreement with fitting points or visual stability.
