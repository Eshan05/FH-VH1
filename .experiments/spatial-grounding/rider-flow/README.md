# L4 motorcycle replacement, Intersection 330-360 s

Use the project pybench 3.12 Python from .experiments/spatial-grounding.
Run rider_runs.py rider_inputs (GPU; caches merged 4K motorcycle centres in rider-cache,
first 25 frames from tracking/merge/Intersection330), flow_runs.py flow_video --riders,
flow_runs.py verify_flow --riders, rider_runs.py rider_eval and rider_runs.py rider_video. Videos refuse
overwrite. Requires existing margin-flow baseline, small/ crops, L3 inputs
and matching paint-strip.png. flow_runs.py gate_review generates gate-all.jpg.

The original L3 motion estimates define the same map in both runs. Only
motorcycles are replaced after geometry fitting. Association uses 4K points,
gap_join uses half scale. IDs in tracks.csv are 10000 + riders.csv id.
No interpolation of missing observations; motorcycle speeds withheld because
these centres have not gone through L2 contact-point smoothing. IDs are not
unique vehicle counts. 289 fragments became 255 IDs via 34 candidate joins.
Non-motorcycle rows and slow-group output match baseline. A complete
northbound movement now takes precedence over a partial exit.

Gate review: fixed x=690, y>=1400 in 3840x2160, direction by image x.
Manual marks from six sequential strips (25 frames each), one-to-one within
1.5 sample intervals and same direction. 5/21 before vs 21/21 after,
13 right and 8 left, no extra crossings here. All 21 steps were consecutive
observations, so this gain should not be attributed to gap stitching.
Four lacked a road link at the first sample past the line. Complete paths
22 to 34 are outputs, not ground truth. Of five prior misses, all tracked,
two expected side labels, two withheld and one conflicting. Inspect misses.csv.
The video shows two five-second windows with counts reset per window.
Not evaluated as general precision, vehicle totals or real-time performance.
