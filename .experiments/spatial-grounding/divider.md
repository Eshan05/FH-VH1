# Baner divider registration

Inputs and map provenance: [link check](link-check.md), plus the Intersection SRT
under artifacts/l3/verified and road.jpg (frame near 330 s, 1440 x 810).
Run divider.py for measurements or flow_runs.py divider_video for measurements plus
video with the pybench Python 3.12 environment. CSV files are rewritten;
use fresh MP4 output names. L2 and the original tracks are not modified.

Use the mean signed perpendicular distance to the two OSM one-way lines
as a proxy for divider position. Fit only the transverse translation on
seven manually marked lower-left divider points; shift east -4.45 m and
north -9.97 m. No vehicle data used for fitting. The seven opposite divider
marks are held out, not independently surveyed. Median absolute transverse
residual falls from 7.02 to 3.89 m, but all seven cross to the opposite side
of the midpoint (2.09 to 4.68 m past it). This is overcorrection. Neither
along-road position nor the OSM midpoint assumption is validated.

On the prior 8 through vehicles (197 observations), nearest carriageway
agreement improves from 123 to 197; with the heading and distance gates
from 170 to 194 (3 abstentions). This is not a test of turns, side roads,
stopped vehicles or individual lanes. The video uses reference-frame
divider marks and unsnapped vehicle positions. Do not deploy this shift.
Next test rotation plus translation against separate nonparallel road
features and new footage; do not score a fit on its own control points.
