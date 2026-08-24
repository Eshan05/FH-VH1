# Baner Road | L4 replay

[30 s replay](l4-replay.mp4) / [slow group close-up](visible-span.mp4) / [height comparison](l4-heights.mp4) / [short cut](l4-highlights.mp4)

**What held up:** vehicle centres can be assigned to the two painted lanes on part of the northwest inbound carriageway. Six entry/exit combinations have repeated support. **What did not:** the number of slow vehicles and the lengths in metres depend materially on height. Keep this as an offline experiment, not a change to production tracking, speed or queue reporting.

## Evidence

Intersection frames 9890 to 10784 (330 to 360 s), stride 6 at 30000/1001 fps. The replay is sampled at about 5 Hz. The close-up uses every source frame at half speed, holding each sample for six frames. No track positions were created between observations.

- [Network and counts](network.geojson): fitted link polygons, observed side paths, lane polygons, lane axes, individual continuous crossings, representative desire lines and time-indexed centre spans. [Apparent vehicle extents](visible-extents.geojson) are a separate layer. Longitude first, WGS84. Map reference: [OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright).
- [Positions](positions.geojson) / [flat table](positions.csv): 17,505 observations, 354 track IDs, 377 paths and 480 consecutive pieces. Join on source_frame and track_id. The maximum difference back to the source centres is 0.026 px, a serialization check, not world accuracy. IDs are not a vehicle census.
- [Per-lane table](lanes.csv), [crossings](movements.csv), [groups](queues.csv), [outline estimates](outlines.csv) and [sensitivity](sensitivity.csv). Select model=road for the working projection. The three models are alternatives, not three datasets. The two older road-flow.mp4 and scale-check.mp4 files refer to the [centred-only baseline](centred-queues.csv), not the final replay.

## Lanes

The [raw pavement composite](road-strip.png) and [projected edges](road-strip-edges.jpg) support a dashed split and outer edge on the NW-E approach. The earlier [120 s strip](earlier-lanes.jpg) gives a particularly clear view of the same markings with very little traffic. No unsignalled median-side / outer-side position elsewhere was promoted to a physical lane.

The 91.72 m effective camera model comes from the [two-arm fit](../calibration/elevation.md). The replay retains the previous [class-flow](../class-flow/README.md) IDs, corridor, direction and gate observations. It does not use their lane, route, speed or queue labels as answers. It projects the original centres and lane polygons onto the same plane, identifies the dominant directed link and rejects centres within 10% of a lane width of any polygon boundary, including the end caps. Station is distance along the projected lane axis in the observed travel direction. A centre inside the envelope is a candidate, not necessarily an assignment. A centre does not assert that a vehicle fits entirely in a lane.

| Lane | Axis | Assigned observations | Distinct IDs | Speed samples | Median sample speed |
|---|---:|---:|---:|---:|---:|
| Median | 64.2 m | 989 | 21 | 944 | 8.4 km/h |
| Outer | 63.3 m | 1,420 | 40 | 1,339 | 7.4 km/h |

2,409 assigned observations across 59 IDs, with two IDs seen in both lanes. 493 other centres inside the bands were too close to a boundary. Of the rest, 1,803 NW-E observations are outside the measured bands. There are 8,123 main-corridor samples in total, 184 branch, 4,083 junction, 4,716 outside, 399 unresolved. Missing lane values are not zero occupancy. Speed summaries weight observations, not distinct vehicles. No measured absolute speed reference was available.

- New hand marks on [9974](check-9974.jpg), [10304](check-10304.jpg) and [10682](check-10682.jpg): 36 matching assignments, two abstentions at the ends of the measured section, no opposite assignments in [38 picks on 23 IDs](audit-new.csv). Nearest centre within 24 rectified pixels, no label filter or reused match. Larger vehicles only; not a motorcycle test or blind accuracy sample.
- On [35 previous picks](audit-previous.csv), 30 matches and five unassigned including one missing observation. The source at 10640 lacks ID 253; it was not filled. Both sets are from the same site. The data do not establish recall over all road users.

## Crossings

For each contiguous piece, require three consecutive in-gate observations, a junction visit and three consecutive out-gate observations. A gap before the entry gate or after the exit gate need not destroy the crossing. Count one event per qualifying gate transition, not one per frame. Determine left/right by the signed angle in east/north between [observed gate headings](headings.csv) (one displacement vote per path above 1 m). Within 45 degrees is through, beyond 135 is a reversal. Require at least two paths supporting each gate heading. Representative lines are real counted paths closest to the median resampled shape, not straight origin-destination chords.

| Origin | Exit | Movement | Count |
|---|---|---|---:|
| NW inbound | SE outbound | Through | 8 |
| SE inbound | NW outbound | Through | 9 |
| NW inbound | Side A | Left | 6 |
| SE inbound | Side A | Right | 2 |
| Side A | NW outbound | Right | 2 |
| Side A | SE outbound | Left | 3 |

**17 through, 9 left, 4 right.** Use counted=true, not merely status=continuous. All 30 have the same classification under the three aligned models. The calibration transforms differ by similarity, so shared angular and normalized lane decisions are expected, not independent validation. The source keys south and north are camera-side labels for side A and side B, not compass directions. Side A's outgoing course is about 44 degrees true.

Six source crops per candidate: [1](crossings-1.jpg), [2](crossings-2.jpg), [3](crossings-3.jpg), [4](crossings-4.jpg), [5](crossings-5.jpg). The rider on path with track 10069 visibly leaves via side B but is that gate's sole heading observation. Tracks 100, 10021 and 10101 have gaps in the gate-to-gate evidence. All four stay out of the totals. The sampled crops support the movements, not perfect identity or exhaustive counts. Tracks 154 and 203 look like three-wheelers despite inherited van and car labels. Neither is in a reported slow group. No ID-specific changes were applied.

## Traffic and extent

- Seven consecutive samples give a centred 1.2 s least-squares speed. At a piece end with no future support, fit only the six observed samples over the previous second. Mark these as trailing; never reach through a gap. The alternative with no trailing estimates lost the tail of a still-visible group before frame 10640. With trailing support, 46 frames with groups become 52, and the largest centre span rises from 18.94 to 19.26 m. The old groups table is retained for comparison.
- Require a large-vehicle candidate (including unresolved cases only where plausible classes are all eligible), observed station range exceeding a lane width in the same piece, speed at most 5 km/h for at least 1 s in one lane, then at least two such neighbours 2.5 to 10 m centre-to-centre apart with a total span at least 3 m. A fast or unconfirmed intervening eligible centre breaks the group. Riders and three-wheelers as labelled are not included. The mobility veto can miss an entire stopped queue. These are slow-group observations, not independent jams, and no stop-line or discharge inference is made.
- The 56 group observations occur in 52 of 150 frames. In 26 frames at least one identical adjacent pair survives all three height models. The 19 complete, 7 partial and 30 unmatched pair sets describe the 56 group observations, not occupancy percentages. The extent is an arc on one lane, never a chord cutting across a bend. near_start / near_end indicate possible censoring within a 10 m spacing of the measurement limits.
- [Image-motion check](image-checks.csv): seed corners in the previous stabilized vehicle patch, track them forward and backward, require subpixel round trips and a majority of at least four consistent vectors. No next centre is used to seed flow. All 136 member observations in the working groups had five consecutive flow steps and trailing one-second displacement within the speed threshold; one is just 4.999 km/h. The [62 trailing checks](trailing-audit.csv) agree on which side of 5 km/h each falls, including 44 above threshold. On [36 complete visual displacement pairs](image-marks.csv) the median absolute error was 0.62 rectified px for image flow and 1.07 px for tracked centres. These checks share the source images and assumed scale. They do not certify speed.

| Aligned assumption | Frames with groups | Group observations | Largest centre span | Frame |
|---|---:|---:|---:|---:|
| Relative 70.46 m | 89 | 114 | 28.51 m | 10580 |
| Road fit 91.72 m | 52 | 56 | 19.26 m | 10628 |
| Terrain 109.67 m | 26 | 26 | 22.31 m | 10604 |

[Frame 10628](peak-span.jpg) shows four slow centres: IDs 253, 256, 234, 208. The visible group extends about 24.8 m including the outer ends. For the same four bodies the visual span scales from 19.0 to 29.6 m, but reapplying the speed rule at the high end retains only the first three. At frame 10604 all models include the same four: 18.6, 24.3 and 29.0 m respectively. This is a sensitivity study, not a confidence interval. The heights are effective camera-plane separations, not elevation above sea level.

### Visible ends

The additional estimate uses a lane-axis chord of the detector box and a separate colour step across a narrow image strip through the vehicle centre. A fit to length and width by inverting the absolute image Jacobian was ill-conditioned or implausible for most vehicles; only 258 of 1,823 eligible boxes passed. The image edge alone sometimes picks a windshield. Average the chord half-length and edge offset only if they differ by at most one third of the half-length. Reject clipped boxes, missing or discordant edges, and expansions beyond the measured lane. There were 44 usable estimates of 56; nine failed end checks, three exceeded coverage. An occluded bus nose was not assigned a full extent. This is the visible outline on the assumed plane, not a surveyed bumper or tyre contact.

| Visual reference | Paired estimates / marked ends | Median absolute end error | Box alone, same subset |
|---|---:|---:|---:|
| [First-pass group peaks](ends-review.jpg) | 17 / 18 | 2.67 px | 6.79 px |
| [Other IDs](ends-hold.jpg) | 19 / 24 | 2.63 px | 4.99 px |
| [Earlier clip](earlier-ends-0.jpg) | 15 / 23 | 2.24 px | 6.52 px |

Errors are on the 24 px per model metre inspection tiles. Both 330 s sets informed the choice of paired estimator. The earlier time check used three frames (3632, 3746, 3860), registered to frame 9890 with features outside the main corridors. Its inbound strip is almost empty, so the endpoint check includes other carriageways; it is not a validation of lane coverage or slow groups there. A partly cropped vehicle has no reliable front and is excluded by the shared border guard. These are hand estimates, not precise ground truth. See [first pass](ends-audit.csv), [other IDs](ends-hold.csv) and [temporal check](ends-earlier.csv).

## Local replay

Run from the sibling calibration directory with the project's artifacts/pybench/env-3.12/Scripts/python.exe, OpenCV, NumPy, pandas, SciPy, Pillow, local Segoe UI and FFmpeg. The scripts use existing ignored local inputs, not a clean-checkout release. In addition to [calibration inputs](../calibration/elevation.md), retain the original Intersection MP4, approach30 and pulse120 kinematics, the GeoTrax frame transforms, class-flow tracks / merged boxes / traffic layer, margin-flow checks and the road_* visual mark CSVs. No detector rerun, survey, clean-checkout test or production changes.

1. road_base.py road_strips, road_studies.py road_flow. The latter projects all three models and emits the tables and road layers. The centred-only baseline is also regenerated.
2. road_runs.py road_check_views, road_runs.py road_audit, road_studies.py road_motion_check, road_runs.py road_review. The review produces the stabilized map background as well as contact sheets.
3. road_base.py road_ends_view and road_base.py road_ends_view --hold for the manual inspection tiles. road_studies.py road_envelope for body spans and audit tables. road_runs.py road_earlier for the time transfer.
4. road_studies.py road_video and road_runs.py road_outline_video. Use --preview to inspect frames first; the encoders refuse existing movie names. check_traffic.py check_road_flow runs the synthetic, serialized-data and decoded-video checks. The optional inline highlight is a cut of seconds 9 to 14.4 of the replay followed by the close-up.

Method references: [USDOT-hosted drone intersection study](https://rosap.ntl.bts.gov/view/dot/62566/dot_62566_DS1.pdf#page=40), [SUMO lane-area detector concepts](https://sumo.dlr.de/docs/Simulation/Output/Lanearea_Detectors_%28E2%29.html), [OpenCV forward/backward tracking](https://github.com/opencv/opencv/blob/5.x/samples/python/lk_track.py), [drone versus infrastructure measurement geometry](https://www.scitepress.org/PublishedPapers/2021/104580/104580.pdf#page=7). Thresholds and checks here are experimental, not a replication of those tools or a traffic engineering standard.
