# L4 pixel-to-road experiment | Intersection 330-360 s

## Calibration commands

Run from this directory with the project interpreter. Use the original script
stem as the selector, followed by its original arguments. For example:

```powershell
rtk proxy python check_traffic.py check_east
rtk proxy python network_media.py network_pack --help
```

Use one study per process. Importing a study can require local telemetry and
map inputs. The selectors below replace individual scripts; the existing
[family runners](../README.md) and check_elevation.py remain separate.
Section comments in each module record the original source names. Geometry,
labels and frozen controls remain alongside the code.

| Module | Study selectors |
| --- | --- |
| [road_base.py](road_base.py) | `road_strips`, `road_ends_view` |
| [road_studies.py](road_studies.py) | `road_flow`, `road_envelope`, `road_motion_check`, `road_video` |
| [approach_rules.py](approach_rules.py) | `approach_modes`, `approach_assign`, `approach_audit`, `approach_hold`, `approach_extension`, `freeze_queue_modes` |
| [approach_routes.py](approach_routes.py) | `approach_paths`, `approach_context`, `approach_verify`, `approach_edges`, `approach_video`, `approach_context_video` |
| [junction_geometry.py](junction_geometry.py) | `junction_views`, `junction_paths`, `junction_motion`, `junction_gates`, `junction_patch`, `junction_map` |
| [junction_evidence.py](junction_evidence.py) | `junction_transfer`, `junction_boxes`, `junction_checks`, `junction_routes`, `junction_novel`, `junction_compare`, `junction_holes` |
| [east_routes.py](east_routes.py) | `east_replay`, `east_approach`, `east_span`, `east_extent`, `east_gap`, `east_evidence`, `east_video`, `east_entries` |
| [continuity_base.py](continuity_base.py) | `continuity_source`, `continuity_boxes`, `continuity_score`, `continuity_gaps` |
| [continuity_match.py](continuity_match.py) | `continuity_motion`, `continuity_order`, `continuity_pixels`, `continuity_long`, `continuity_spaced`, `continuity_stop`, `continuity_neighbours` |
| [continuity_evidence.py](continuity_evidence.py) | `continuity_final`, `continuity_overlap`, `continuity_reviewed`, `continuity_dwell`, `continuity_departure`, `continuity_reobserve`, `continuity_traffic`, `continuity_views`, `continuity_result` |
| [continuity_render.py](continuity_render.py) | `continuity_film`, `continuity_cases`, `continuity_map`, `continuity_overview` |
| [continuity_physical.py](continuity_physical.py) | `continuity_bodies`, `continuity_queues`, `continuity_texture`, `continuity_support` |
| [playback_review.py](playback_review.py) | `playback_checks`, `playback`, `playback_cases`, `playback_compare`, `playback_queues`, `playback_roofs` |
| [network_base.py](network_base.py) | `network_links` |
| [network_evidence.py](network_evidence.py) | `network_crops`, `network_flow`, `network_tail`, `network_build` |
| [network_queues.py](network_queues.py) | `network_groups`, `network_bounded` |
| [network_reports.py](network_reports.py) | `network_body`, `network_export`, `network_partial` |
| [network_media.py](network_media.py) | `network_movie`, `network_pack` |
| [terrain_fit.py](terrain_fit.py) | `fleet`, `height`, `vector_scale`, `road_points` |
| [camera_fit.py](camera_fit.py) | `rotation`, `angle_check` |
| [check_traffic.py](check_traffic.py) | `check_approach`, `check_continuity`, `check_east`, `check_junction`, `check_network`, `check_playback`, `check_road_flow` |

Library-only sections have no command: road_metrics.py remains independent;
road_draw lives in road_base, continuity_links in continuity_base,
network_motion, network_events and network_sections in network_base, and
network_waiting and causal_motion in network_queues.

**Update:** [Road elevation, corrected divider sampling, and transfer to Multi Road](elevation.md). The original fit below sampled the SE divider twice. It is a historical baseline, not evidence of scale, and rerunning registration now uses both arms.

Local study only. No changes to tracked vehicle positions or production calibration.

## Results

- L2 SRT camera pose and flat ground give east/north via ray-plane intersection. H is the equivalent image-to-plane homography for frame 9890. Divide by the homogeneous third coordinate before computing lengths. For later frames use H times the L3 frame-to-reference transform. The ground point must be on the road, not a roof.
- At x=1920, local horizontal/vertical cm per pixel at y=270,1080,1890 are 3.68/4.91, 3.09/3.46, 2.66/2.57. These are model predictions. For projected point p, J=(H[:2,:2]-outer(p,H[2,:2]))/w, w the homogeneous denominator. optics_runs.py verify checks numerically against finite differences and L2 at these probes. For finite displacement transform both endpoints; for local uncertainty propagate J Cov(pixel) J^T, separately accounting for pose/ground uncertainty.
- Visual: SIFT on projected roads vs [Esri World Imagery](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer), ratio 0.8, mutual nearest and deduplication, similarity RANSAC at 1 m. 16 ratio matches, 11 mutual, 2 inliers. Reject (minimum 8). Repeated satellite keypoints produced a degenerate fit without filtering. Apparent junction changes and occlusions limit correspondence.
- Roads: estimate divider and side-road axis from L4 traffic geometry. Select nearby direction-compatible [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) ways by geometry and road class. Robust soft-L1 least squares on signed lateral distances to the paired carriageways (mean signed distance) and side road, with yaw regularization. Centre offset east -14.85 m, north -3.69 m, rotation -2.77 degrees. No fitted scale; optics_runs.py verify checks J^T J unchanged. Way selection assumes a divided road and crossing branch, and relies on the current GeoJSON ordering. It is not general intersection recognition. A straight road alone poorly constrains along-road translation.
- Four approximate checks (checks.csv, marked manually before fitting, not inputs to registration) give median discrepancy 15.07 -> 4.41 m; worst after fit 8.52 m (errors.csv). Same junction and same imagery, not independent survey truth. Two apparent divider tips span 25.87 vs 35.06 m. Do not infer a scale multiplier from ambiguous or rebuilt landmarks.
- Temporal check: 12 static patches, 29 nonreference samples each at ~1 Hz. 225/348 survived correlation >=0.8 and peak margin >=0.06, spanning 11 patches. Apparent displacement median 0.469 -> 0.018 m and p95 0.728 -> 0.039 m from per-frame telemetry to L3 stabilization. Worst stabilized 4.16 m: matching outliers remain possible. Integer patch centres vs fractional reference coordinates introduce subpixel rounding. This is repeatability on accepted matches, not absolute accuracy. The rigid road correction cannot reduce these distances.
- roads.mp4 shows two ~5 s windows at ~5 fps. Both sides stabilized; only the right uses the road correction. Lines are road centrelines, not lane boundaries.

## Recheck

Use the project artifacts/pybench/env-3.12 interpreter. Existing inputs: original MP4, verified SRT, L3 transformation CSV, local OSM XML and class-flow/traffic.geojson. Run scene.py (fetches missing tiles), mapview.py, register.py, optics_runs.py drift (requires ffmpeg and a fresh output path; refuses video overwrite), optics_runs.py verify. Preserve the same imagery and CSV annotations for comparison. optics_runs.py verify alone checks existing results.

## Next test

Use known road-plane distances in nonparallel directions at several depths. Fit only a scale adjustment first, then compare a pose or plane refit on withheld points. Reject if errors worsen away from the centre. Repeat across junctions before promoting. No assumed vehicle lengths or fixed scene offsets.

Method references: [road network alignment](https://www.mdpi.com/2072-4292/16/3/482) (motivation, not a reproduction), [planar projection](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html), [USGS UAS calibration guidance](https://pubs.usgs.gov/publication/ofr20231033).
