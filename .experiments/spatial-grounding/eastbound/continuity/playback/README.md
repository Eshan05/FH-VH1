# L4 playback | Keeping the vehicle markers steady

[18 s comparison](compare.mp4) | [Full road, stabilized](stable.mp4) |
[Full road, exact sampled centres](road.mp4) | [Queues](queues.mp4) |
[14 close-ups](cases.mp4) | [Original measurements](../result/map/positions.csv)

This is **offline presentation**, not a new tracker. Use [../result/](../result/)
for positions, counts, lane membership, distances, speeds and crossing decisions.
Do not extract new measurements from the films. They cover the same short
Baner Road window, not the entire recording.

## What to look for

- **0:00 in the comparison:** the white coach on the left approach. A switch
  between two previously reviewed boxes used to move the dot across the
  roof. The white-centred marker in the stabilized film is a *visual anchor*.
  It does not merge the track IDs. The exact-centre film leaves this jump in.
- **0:06.4:** the sign. Image features on the fixed sign can appear to
  confirm a stop even while the vehicle moves. Rejecting them was important.
- **0:11.4:** a real gap. The green marker for the three-wheeler is absent
  for nine samples between frames 11570 and 11630. A nearby blue marker is
  a different track. Chapter 10 of the close-ups (1:09) isolates this ID.
  In chapter 13 (1:30) the rider still ends early at 11780. The little bars
  in each chapter mark actual observation times; the cursor is playback time.
- The last nine-vehicle outer group has a measured visible span on **two**
  of five samples. The two end marks and the 57.6 m maximum are supported
  at 11954, not at 11948, 11960 or 11966. The table reports its labelled
  sample, not a value inferred from the intervening camera frames.

## Why this looks different

The camera is real footage, not blended video. [Registration](clock.csv)
covers 2,081 images (9890 through 11970); all 347 original anchor transforms
were retained. Minimum feature support was 2,080, worst residual 0.52 px.
Largest successive change in a subsampled full-frame mean was 0.72/255.
This is not evidence against local lighting changes. The full-road and
queue movies stop at the last sampled image, 11966, rather than extrapolating
for the last four images. Each is 2,077 pictures at 30000/1001 fps, 69.30 s.
The 14 chapters have the original cut times (3,150 pictures, 105.105 s).

On the **exact-centre** replay, the dot moves along a line only if both ends
are observed on the same consecutive piece. At each analysis timestamp it is
at its original measured centre. A lost dot fades at its last point for at
most one sample interval, disappearing by the missing time. Small pale ticks
are past detector samples. Each trail segment fades by its own age (2.6 s,
4 s for the entry cohort); losing the current head does not clear the trail.
Hollow dots have a real centre but do not count in that panel's assigned
total. They require an in-scope observation on both sides within the same
unbroken piece.

[Coverage](coverage.csv), using the same timestamp and ID definition before
and after. A break is a later return of the same ID after one or more missing
display times. These are overlapping views, not counts of distinct vehicles.

| Panel | Original samples | Extra real context | Breaks before | Breaks after | One-sample breaks before / after |
|---|---:|---:|---:|---:|---:|
| Left eastbound approach | 8,886 | 483 | 138 | 104 | 55 / 42 |
| Left entries | 7,683 | 0 | 35 | 35 | 17 / 17 |
| Road map | 18,188 | 1,066 | 285 | 139 | 92 / 57 |

The 35 entry interruptions still contain **98 missing times**. In particular,
car 405 has 30 of them. The repeated brief appearances behind the coach are
not filled by a stationary guess. The [earlier view checks](../views/decisions.csv)
found no strong proposal for 25 of its missing times and only a single view
for five. This is a remaining source of visible interruption.

## Checks on the motion

1. [Remove one interior sample](held.csv) and compare display methods against
   the recorded centre. On the 36,649 eligible main-clip observations, the
   median error was 5.50 rectified pixels for holding versus 0.29 for moving
   between neighbours. Median error was lower on all six clips. Tracker
   positions are not independent ground truth.
2. [Inspect actual intermediate frames](midpoints.csv) using the
   [first](probes-1.png), [middle](probes-2.png) and [last](probes-3.png)
   crops. Of 18 selected examples, 16 had [usable marks](marks.csv).
   Median offset: 13.16 to 2.25 rectified px. Moving won 15/16. One abrupt
   change got worse (2.56 to 3.69 px). These are selected checks, not recall.
3. [Alternating boxes](../reviewed/footprints.csv) on **one** coach produced
   35 switches. The separate stabilized film uses a shared point just for
   display when already-reviewed footprints change on consecutive observed
   frames. No line crosses a piece boundary. Flow evidence never creates a
   new observation. [Central features](body-flow.csv) rejected four of 177
   steps and locked onto a sign on another step. [Five patches](body-patches.csv)
   rejected eight. Excluding features on the [existing survey mask](../../../approach-flow/persistent-colour.png)
   allowed [177 consistent steps](body-masked.csv) with at least nine inlier
   features in each direction. At 10898 this changed the displacement from
   -0.07 to +7.67 px, matching visible motion. This test does not establish
   generalization to another vehicle or camera.
4. Choose one actual observed reference in motion-compensated coordinates
   minimizing the largest offset; do not average detector boxes. On
   [seven marked switches](bodies.png), median absolute horizontal offset
   from the visible body midpoint fell from 24.14 to 9.62 px (medoid: 12.88).
   Median discrepancy in **change** of x fell from about 50 px to below one
   pixel, below the precision of these manual marks. The [sign check](body-challenge.png)
   has eight readable frame pairs and one obscured end. See [errors](anchor-checks.csv)
   and the [red observed / green visual comparison](body-check.jpg).
   At an occlusion the visual anchor can land on the sign in front of the
   vehicle. It is not a detected point on the sign.
5. Preserve all nine queue measurements for that coach exactly. Returning
   to their offsets over [one second](anchors.csv) introduced three reverse
   steps. [Distance-based easing](anchor-arc.csv) introduced none outside
   the pinned observations and preserved the marked handoffs. A measured
   centre can itself move backwards. No change to the original result files.

### Encoded comparison

Count pixels in the 1600 x 238 map that drop from at least 70 luma levels
above the bare map to less than 20 above it. This includes motion as well as
erasure. The metric is a check on abrupt visual change, **not a flicker or
accuracy score**. The fading trails are intentionally dimmer at older ages.

| Comparison | Before | Exact centres | Visual anchor |
|---|---:|---:|---:|
| 95th percentile cleared pixels, same 346 sample steps | 3,112 | 1,740 | 1,731 |
| Worst step, same sample times | 4,072 | 1,921 | 1,907 |
| Worst step at video cadence (old frame held for 6 ticks) | 4,072 | 509 | 492 |
| Median pixels at least 25 above the map, sample times | 12,293 | 13,100 | 13,094 |

[Controls](road-transitions.csv) | [Stabilized](stable-transitions.csv).
Restoring context *alone* did not solve the flashing: before encoding, the
95th percentile went from 3,168 to 3,320 pixels. Segment fading and the
smaller re-detection marks mattered. Marker ink was present near all 8,886
assigned left, 7,683 entry and 18,188 mapped centres in the stabilized
encode. A colour check cannot validate identity or physical position.

## Local workflow

Use the project pybench 3.12 interpreter from [calibration](../../../calibration/).
Keep these outputs; the producers refuse to replace completed tables and
films. The [preflight and methods](protocol.md) and manual CSV marks belong
with this experiment. The JPGs named road-*.jpg are early development
previews, not the final joined strokes in the MP4. coverage.interrupted.bin
is an unusable interrupted write, not an input.

- Baseline inputs: playback_review.py playback_checks clock, coverage, held (separate
  commands); playback_runs.py playback_probes inspect, then compare with marks.csv.
- Control: playback_review.py playback. Visual anchor: playback_review.py playback_roofs sheet, flow,
  challenge, patches, masked (separate commands); playback_runs.py playback_anchor then
  playback_runs.py playback_anchor --arc. The inspection marks are only for evaluation.
- Movies: playback_review.py playback --stable, playback_review.py playback_queues, playback_review.py playback_cases,
  playback_review.py playback_compare. The comparison is cropped, same-time playback of
  the two saved movies. Offsets are listed in playback_review.py playback_compare.
- Stats: playback_runs.py playback_metrics (exact control), playback_runs.py playback_metrics stable.
  Read-only verification: playback_runs.py playback_metrics --verify; decoded all 9,927
  frames in the five films and compared 36 matched regions at the start,
  middle and end of the cuts. All 85 read-only checks passed:
  `-m unittest check_traffic check_elevation`.
