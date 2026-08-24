# Traffic-derived network experiment

Inputs: see ../network.md. Run ../discover.py for CSV and GeoJSON outputs,
../flow_runs.py flow_video for those outputs and the 340-345 and 351-356 s replay, and
../flow_runs.py verify_flow to check exports. Use the project pybench Python 3.12
environment. CSV/GeoJSON are regenerated; use a fresh filename for video.

No divider vertices from the earlier manual network are used. Estimate the
main axis from long track displacements; infer its lateral origin using the
two opposing flows, and the junction location from transverse movements.
Moving track medians per longitudinal bin give lateral quartiles, with
interpolation in sparse regions. Estimate the road divider between opposing
streams and a lane split within the NW eastbound stream. This is not a
general road detector: thresholds, side gates, margins and the supported
lane span are specific to this camera. The SE westbound stream is sparse.
The screen-side gate names north and south mean upper-left and lower-right,
not measured compass headings. Geographic coordinates use L2's reference
pose; map bias is unresolved. OSM IDs are contextual (see ../link-check.md).

Related work: [lateral trajectory clustering](https://onlinelibrary.wiley.com/doi/10.1155/2023/5583901)
and [trajectory analysis at junctions](https://www.tandfonline.com/doi/full/10.1080/10095020.2020.1843374).
These are heuristic tests, not reproductions of either paper.

A route needs at least three observations on both gates, junction passage,
150 reference pixels of travel, no jump over 110 pixels and at most one
missing sample at a time. 9 through, 13 turning candidates, 1 partial exit.
The latter has no confirmed origin. No count is guaranteed a unique vehicle.
The 30 s geometry and paths appear as context behind live positions.
The 197 previously selected through-road samples all agree in direction.
Of ten earlier frame 10040 visual lane picks, five match, five abstain
(versus seven and three with the manual method). This is a coverage
regression, not a reason to replace the manual method yet. Same-scene checks
are not independent accuracy estimates.

Slow groups are candidates, not queue lengths. Cars, vans, trucks and buses
with >35 px longitudinal range, <=5 km/h for six consecutive eastbound
observations, at least two members in one lane, 2.5-10 m centre spacing.
Shorter gaps are skipped to reduce duplicate boxes. No parked-vehicle or
identity guarantee. All spans are restricted to the visible lane section
and potentially truncated. 55 group-frame rows, not 55 independent events.
No proof of full head/tail, stop-line coverage or an all-mode queue.
