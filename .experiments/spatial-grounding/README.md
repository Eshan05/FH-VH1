# FH-VH1 L4: calibration research and baseline

## Experiment commands

Use the project benchmark interpreter. Run one experiment per process: some
studies set global OpenCV state, modify import paths or select shared caches.
Keep the working directory, input files and trailing arguments specified in
the study notes. A family runner's `--help` lists its commands without loading
the detector or opening the recordings. Some commands write fixed filenames;
use an isolated copy of a study before repeating a run you want to keep.

For example, from FH-VH1:

```powershell
$py = "artifacts/pybench/env-3.12/Scripts/python.exe"
$study = ".experiments/spatial-grounding"
rtk proxy $py "$study/calibration/optics_runs.py" verify
rtk proxy $py "$study/transfer-oblique/transfer_trials.py" check_transfer
```

Each command below replaces the same-named standalone script in that
directory. For example, `compare.py M` becomes `transfer_trials.py compare M`.
For the four temporal queue commands, see the separate
[waiting and zero-lag comparison](accuracy/queue-trial/README.md#temporal-comparisons).
The original implementations and study notes can also be inspected at
commit `ce96184`. Shared algorithm modules and independent test suites keep
their original paths.

| Runner | Commands (formerly individual Python files) |
| --- | --- |
| [accuracy/queue-trial/five_runs.py](accuracy/queue-trial/five_runs.py) | `five`, `five_forward`, `five_video` |
| [accuracy/queue_runs.py](accuracy/queue_runs.py) | `interior_eval`, `intersection_review`, `lag_eval`, `queue_audit`, `queue_evidence`, `queue_transfer`, `queue_validation` |
| [accuracy/reference_runs.py](accuracy/reference_runs.py) | `crossing`, `diagnose`, `expand`, `export_reference`, `film` |
| [audit-all/audit_runs.py](audit-all/audit_runs.py) | `audit`, `frames`, `rare`, `video` |
| [calibration/approach_runs.py](calibration/approach_runs.py) | `approach_close`, `approach_evidence`, `approach_occupancy`, `approach_transfer_video` |
| [calibration/continuity_trials.py](calibration/continuity_trials.py) | `continuity_arrival`, `continuity_centres`, `continuity_challenge`, `continuity_guard`, `continuity_supplement` |
| [calibration/continuity_visuals.py](calibration/continuity_visuals.py) | `continuity_bridge`, `continuity_optical`, `continuity_packs`, `continuity_stories`, `continuity_votes` |
| [calibration/east_runs.py](calibration/east_runs.py) | `east_entry_check`, `east_follow`, `east_review` |
| [calibration/junction_films.py](calibration/junction_films.py) | `junction_box_video`, `junction_exit`, `junction_right`, `junction_transfer_video` |
| [calibration/junction_trials.py](calibration/junction_trials.py) | `junction_audit`, `junction_review`, `junction_verify` |
| [calibration/network_runs.py](calibration/network_runs.py) | `network_queue_review`, `network_review` |
| [calibration/optics_runs.py](calibration/optics_runs.py) | `anchor_audit`, `drift`, `gravity`, `lens`, `scale_check`, `terrain`, `transfer_sensitivity`, `verify` |
| [calibration/playback_runs.py](calibration/playback_runs.py) | `playback_anchor`, `playback_metrics`, `playback_probes` |
| [calibration/projection_films.py](calibration/projection_films.py) | `fleet_video`, `geo_video`, `height_video`, `vector_video` |
| [calibration/road_runs.py](calibration/road_runs.py) | `road_audit`, `road_check_views`, `road_earlier`, `road_outline_video`, `road_replay`, `road_review` |
| [class_runs.py](class_runs.py) | `class_eval`, `class_hold`, `class_video`, `class_views` |
| [flow_runs.py](flow_runs.py) | `divider_video`, `flow_video`, `gate_review`, `link_check`, `network_video`, `verify_flow` |
| [gap_runs.py](gap_runs.py) | `gap_eval`, `gap_frames`, `gap_inputs`, `gap_stress`, `gap_video`, `gap_view` |
| [hold_runs.py](hold_runs.py) | `hold_eval`, `hold_frames`, `hold_video` |
| [marking_runs.py](marking_runs.py) | `check_paint`, `inspect_edges`, `margin_review`, `margin_video`, `paint_video` |
| [raw-survey/survey_runs.py](raw-survey/survey_runs.py) | `arms`, `detail`, `fine`, `reel`, `strips`, `survey`, `tiles`, `timelapse`, `zoom` |
| [rider_runs.py](rider_runs.py) | `rider_eval`, `rider_inputs`, `rider_video` |
| [size-flow/size_runs.py](size-flow/size_runs.py) | `measure`, `restore`, `verify`, `video` |
| [small_runs.py](small_runs.py) | `small_check`, `small_control`, `small_link`, `small_replay` |
| [transfer-oblique/comparison_films.py](transfer-oblique/comparison_films.py) | `cold_video`, `comparison_video`, `direction_video`, `reel`, `restart_video` |
| [transfer-oblique/intersection_runs.py](transfer-oblique/intersection_runs.py) | `five`, `intersection_early`, `intersection_refs`, `intersection_split`, `intersection_video`, `members_video`, `opening` |
| [transfer-oblique/junction_runs.py](transfer-oblique/junction_runs.py) | `arrival`, `flowmap`, `junction_cache`, `junction_eval`, `junction_movie`, `junction_tracks` |
| [transfer-oblique/survey_runs.py](transfer-oblique/survey_runs.py) | `picks`, `queue_stills`, `raw_panel`, `road_cache`, `tail_raw`, `zoom` |
| [transfer-oblique/transfer_trials.py](transfer-oblique/transfer_trials.py) | `check_transfer`, `compare`, `pilot`, `restart`, `verify` |
| [vehicle_runs.py](vehicle_runs.py) | `bus_eval`, `bus_video`, `south_probe`, `south_replay` |

## Scope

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
