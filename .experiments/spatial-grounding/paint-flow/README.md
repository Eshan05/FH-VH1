# Baner Road: paint refinement

Offline experiment on the NW eastbound approach only. From the parent directory, run
`python discover.py --paint`, then `python marking_runs.py check_paint` with the project bench environment.
The baseline is the sibling flow/tracks.csv. Video producers are flow_runs.py flow_video --paint
and marking_runs.py paint_video; both refuse to overwrite existing videos. Run flow_runs.py verify_flow --paint
with network.mp4 present.

The cached paint-strip.png is specific to this clip, stabilisation and inferred axis.
30 aligned grayscale samples (30th percentile) suppress moving traffic.
Six narrow bright components near the trajectory prior support a quadratic split.
The accepted interval starts at the first dash and extends 35 reference pixels past
the last. Centres within 4 pixels of the fit are unresolved. The baseline uses
a shorter interval, so this comparison measures the combined change, not fit alone.

35 manually selected vehicle centres in three frames, not independent holdout data.
Match nearest valid car/van/truck/bus centre within 28 crop pixels, no reused IDs.
21 baseline correct vs 30 refined; neither made a wrong assignment in the sample.
Four matched but unresolved, one unmatched. Across 150 frames all 2,896 assigned
centres fall inside their exported polygons. This checks consistency, not physical
accuracy. The approach edges are still inferred; shoulder traffic and slow groups
have not been independently validated. No change to tracking or production defaults.
