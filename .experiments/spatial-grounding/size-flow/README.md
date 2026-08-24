# Relative size trial

From the project pybench 3.12 interpreter run size_runs.py restore, size_runs.py measure,
size_runs.py verify, then size_runs.py video (FFmpeg refuses overwrites). Inputs are local L3,
class-flow, detector replay caches and the original Intersection video.
The adapter selects the sample. No track IDs, lane coordinates or manual
reference labels feed the sizing rules.

Use the scale of a local ground-plane projection to adjust image box
diagonals (divide by square root of pixels per square metre). Compare the
track median to the median among unchanged car tracks seen on-road with
at least ten usable boxes. This proxy is still affected by heading, height
and box quality. Bands below 0.60 and from 1.30 times the reference are
small and large; these are provisional operating choices, not standards.
At least six unclipped boxes required. Exact centre matches restore some
motorcycle boxes, otherwise type-only fallback. Only corridor, junction and
branch rows feed traffic.csv. IDs are not independent physical vehicles.
non_l4.csv is a separate L3 export; pedestrians and bicycles are not silently
added to lane counts. L3 person labels may include riders.

The independent linearised cuboid fit uses motion direction and a height
range. Only one track passed numerical and physical screens; width and
length are experimental, not surveyed. The frame geometry depends on the
L2 flat-road, camera and altitude assumptions. No measured ground-truth
dimensions or cross-camera validation. Synthetic checks validate solver
mechanics, not those assumptions. Original L4 columns are preserved.
