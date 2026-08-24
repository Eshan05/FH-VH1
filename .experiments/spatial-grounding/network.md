# Baner Road local network prototype

Run network.py (exports) or flow_runs.py network_video (exports and 10-second video)
with artifacts/pybench/env-3.12/Scripts/python.exe. Requires the 330-360s L3
run, original Intersection MP4, verified intersection.srt, and the original
Geo-trax transforms named in network.py. CSV/GeoJSON outputs are overwritten;
the MP4 requires a fresh name. These files are local, ignored by Git.

Manual seeds: road.jpg, frame 9890. Two divider polylines, approximate widths
and one visible dashed split. The other lanes are not identified. Traffic
offsets were inspected as a possible [alternative to manual geometry](https://onlinelibrary.wiley.com/doi/10.1155/2023/5583901);
only two track votes on SE-W, so no automatic lane discovery is claimed.

Stabilized box centres, not wheel contact, are compared with the lines in
image coordinates. The lateral margin is 4 reference pixels at 1440 width.
Projected points and roads share the L2 SRT reference pose. No OSM snapping
or divider shift. Way IDs are contextual [OSM references](link-check.md);
the known map offset remains. dir denotes link direction, motion is a separate
offline check with three samples either side. Unknown motion does not rule
out parking. Track counts can include duplicates. Seven grey paths are
continuous observed track segments, not fitted turns or OD totals.
Metrics omit empty lane/frame pairs. No queues estimated.

Of 15,724 valid non-person/non-bicycle track observations over 150 frames,
6,935 get a main-road link and 1,684 a lane. 197 available records on the
eight prior visual examples agree in carriageway direction. On frame 10040
seven of ten visual picks agree on lane, three outside the paint span have
no lane (3, 131, 167). These are diagnostic examples from the same scene,
not independent validation of geometry, tracking or lane accuracy.
