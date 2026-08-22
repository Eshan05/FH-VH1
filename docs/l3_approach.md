# Baner Road east approach | 330-360 s

[Lane replay](../artifacts/l3/approach30/lanes/baner.mp4) |
[Intersection dashboard](../artifacts/l3/approach30/dashboard/index.html) |
[Raw time comparisons](../artifacts/l3/trip.jpg)

The dashboard is intersection-wide. Lane counts are a separate, much narrower
measurement: cars, vans, trucks and buses only, on the carriageway moving
lower-left. No motorcycle lane attribution, junction flare or far-side inference.
The 150 scheduled source frames 9890 through 10784 at stride six all have
observations. Of 21,184 track observations, 20,825 have valid L2 motion.
Validity is not accuracy. A track is not necessarily a distinct vehicle.

## Calibration and checks

The dashed paint in the raw east crop (top 1000 pixels, rightmost 1440,
scaled to 864 x 600) anchors a piecewise divider. Only x=320..725 is used.
The two side limits are approximate image corridors, not surveyed boundaries.
Centres use the local displacement of the Stabilo-corrected bottom point.
The white car at x~620 stays at the shoulder as traffic passes and is excluded.
The vertical gate x=500 counts at most one leftward crossing per ID, requiring
adjacent samples in the same lane. Counts of 9 median-side and 6 outer-side
are estimates, not manually verified volumes. See assignments.csv and lanes.csv
beside the lane replay. A missed detection or changed ID can lose a passage.

Raw visual counts were made before lane inference. See configs/l3_baner_visible.json
for initial x picks and lanes.csv for the original manual column. Each pair
is median-side / outer-side. Later review is not an independent test.

| Source frame | Initial visual | Model | Second look |
|---|---|---|---|
| 10040 | 3 / 4 | 3 / 5 | White vehicle near x=330 omitted initially |
| 10340 | 4 / 3 | 4 / 3 | Bus near divider, assignment uncertain |
| 10640 | 6 / 6 | 5 / 5 | Two small autos near x=680 and 712 appear to be three-wheelers |

Three of six initial lane counts agreed exactly; mean absolute difference
0.5 vehicles. These are tiny spot checks on the calibration scene, not
accuracy or recall estimates. Raw and annotated snapshots are in lanes/.
The triptych shows each sample at -30, 0, +30 source frames (tighter crop).

## Queue limitation

A stopped-chain candidate requires two adjacent eligible tracks each at
<=1.5 estimated km/h for 11 uninterrupted samples (~2 s), with no moving
eligible track between and <=95 crop pixels horizontal separation. This
gap is a screening heuristic, not bumper distance. No positive chain was
detected; the three raw triplets also showed traffic advancing and no clear
sustained stopped chain. This does not verify a zero queue. A creeping line,
two-wheelers, occlusion or a tail outside the crop may be missed. No reliable
stop-line-to-tail measurement or independent positive queue example was
established. Do not report a queue length in vehicles or metres. Validation
needs a full stop phase showing both head and tail, independent timed counts
including two-wheelers, and registered ground distances for metric lengths.

## Local replay

Use the existing tracks and kinematics in artifacts/l3/approach30. The run
used the README TensorRT command with start 330, duration 30 and output
artifacts/l3/approach30/tracking. L2 used artifacts/l3/verified/intersection.srt
and the non-stride6 transforms specified in scripts/replay_l3.ps1. Inputs are
local. From FH-VH1, use a fresh output directory:

```powershell
rtk uv run --locked python -m scripts.baner_lanes artifacts/l3/approach30 artifacts/l3/approach30/check
rtk ffmpeg -v error -n -i artifacts/l3/approach30/check/lane_raw.mp4 -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p -movflags +faststart artifacts/l3/approach30/check/baner.mp4
rtk uv run --locked python -m unittest discover -s tests -p "test_[bl]*.py"
```
