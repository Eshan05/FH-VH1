# FH-VH1 | L4 calibration research and anchor audit

Decision: retain telemetry projection as baseline. Separate projection, object anchoring, and map alignment. No new scale or map correction adopted.

## What transfers

1. Direct georeferencing. [CameraTransform](https://cameratransform.readthedocs.io/en/stable/getting_started.html) is an independent implementation for a projection parity test. Convert DJI yaw/pitch/roll convention explicitly; use the same local road plane and camera centre. Test principal ray, corners, and round-trip with synthetic known poses including nonzero roll. Agreement verifies math, not the actual focal length or height above road. [USGS](https://pubs.usgs.gov/publication/ofr20231033/full) explains the role of control quality. The DJI SRT provides relative altitude and a focal field, not surveyed road height or calibrated video intrinsics.
2. Perspective. [UAVDT road geometry study](https://arxiv.org/html/2605.11900v1) uses operator-selected road points, lane dimensions and grid reprojection. Adopt grid inspection, not the assumption of known lane widths. [deep_vp](https://github.com/kocurvik/deep_vp) has evaluation code for vehicle vanishing points on Brno data. Do not assume transfer to near-overhead views. A vanishing direction alone does not supply metres.
3. Scale. [Sochor et al.](https://arxiv.org/abs/1702.06451) align projected 3D car models to detections. More defensible than mapping the axis-aligned box length directly to vehicle length. Needs suitable models and viewpoint estimates. A fleet prior is an imperfect independent diagnostic, not physical ground truth.
4. Map registration. [Road network alignment](https://www.mdpi.com/2072-4292/16/3/482) distinguishes matching from geographic position estimation. In this footage, the near-straight divider and short crossing arm constrain placement better than scale. Freeze metric trajectories before fitting map translation and heading. Preserve lateral offsets for lanes, never compute speeds from nearest-road snaps.
5. Same event: [Aarush Saxena](https://www.linkedin.com/posts/aarush-saxena_flytbase-hackathon-artificialintelligence-activity-7497379001150210049-y4-v) reports fleet-size scale vs SRT and testing for depth-dependent speeds. [dee6600](https://github.com/dee6600/flytbase-traffic-intelligence) reports camera projection, vehicle-size speed scale and 6.1 m median distance to OSM roads. These are self-reports, not independently validated speed or position labels. Neither snap distance nor our landmark disagreement measures the other.

## Local test

Run optics_runs.py anchor_audit using artifacts/pybench/env-3.12 from the project. Requires existing L3 approach30, transforms, MP4 and ffmpeg. Video output refuses overwrite. anchors.csv uses original L3 labels, not later class reassignments. Video is an 8 s centre crop at 5 fps. Measurements use all valid non-person/non-bicycle observations across the 30 s window, including repeats of each track.

L2 uses bottom centres for stabilized kinematics. discover.py uses centres to derive road geometry and lon/lat, carrying L2 speed through. With identical transforms and reference pose, reproduced stored projection inputs within 1e-5 m after ground projection. Median separation 1.045 m, p95 1.899 m. This is a difference between definitions, not measured position error. A fixed offset cancels in speed, but changes in box height, perspective or occlusion may not.

## Recommended benchmark order (not yet run)

- Compare bottom, centre and estimated footprint centre on the same IDs; use one convention consistently through both position and kinematics. Check stationary drift, adjacent-lane flips, and manually verified lane placement. Evaluate long vehicles separately.
- Verify the projection independently, then test near/far consistency within straight, uninterrupted tracks outside queues and turns. Use both directions; braking and acceleration can mimic perspective effects. Hold out another clip and report usable track counts. Do not optimize away true acceleration.
- Test fleet-scale estimates as a diagnostic against telemetry. Require independent measured distances or reference speeds before claiming absolute accuracy. Use OSM for topology and placement separately.

External code was reviewed through published documentation, not installed or benchmarked.
