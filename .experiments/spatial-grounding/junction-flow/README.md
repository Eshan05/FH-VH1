# Baner Road | L4 junction continuity

[15 s highlights](highlights.mp4) / [Full junction](junction.mp4) / [Vehicle close-ups](close-ups.mp4) / [All four right turns](right-turns.mp4) / [Map](junction.geojson) / [Per-crossing results](transitions.csv)

**22 of the same 30 observed crossings now have stable evidence for a lane or road side at both ends, up from 11.** Of those 22, 17 have it within one second of both gates, and 14 at the gates themselves. All 30 already had a continuous sampled path. More position evidence is not more vehicles, a claim of 22 lane-to-lane assignments, or an estimate of identity accuracy.

A gate is the point in a track where the previous road analysis recorded entry or exit. A stable observation needs four consecutive samples spanning at least 0.60 s on the same approach and side. "At the gate" means that the stable run includes the gate sample; "within one second" measures the time to its nearest end. The unrestricted count can include a position several seconds away. Use the time columns when interpreting it.

## Fixed comparison

The [experiment plan and research](../calibration/junction_protocol.md) separate the original comparison from follow-up checks. The denominator is the counted road rows from [road-flow](../road-flow/movements.csv): 17 through, 9 left and 4 right, covering six ordered routes. The original frame numbers, IDs, gates, sampled centres and [lane evidence](../approach-flow/README.md) are unchanged. The video is Intersection_Merged.MP4, approximately 330-360 s, sampled from frame 9890 to 10784 every sixth frame at 30000/1001 source fps. The [91.72 m effective camera height](../calibration/elevation.md) and 16 rectified pixels per model metre are unchanged. One-pixel image alignment does not establish ground truth in metres.

| Evidence allowed | Entry | Exit | Both | Both within 1 s | Both at gates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original stable evidence | 19 | 17 | 11 | 4 | 0 |
| Original, even one observation | 21 | 18 | 13 | 5 | 0 |
| Original plus old fringe | 20 | 18 | 12 | 4 | 0 |
| Add main gates and use motion at A | 30 | 26 | 26 | 21 | 17 |
| Add main gates and use pavement at A | 28 | 24 | 22 | 17 | 15 |
| Require agreement at A | 28 | 24 | **22** | **17** | **14** |

[All configurations](comparison.csv) / [Original audit](audit.csv) / [60 endpoint decisions](endpoints.csv) / [Gate samples](gate-samples.csv) / [Sensitivity by endpoint](end-sensitivity.csv)

- **Main road.** Measure from the median toward the outside using the mapped end, nearest masked and unmasked edges, and supported paint or stream splits. Paint is evidence only on NW inbound. NW outbound has traffic streams; the SE arms support coarse side only. Existing evidence wins ties in time. For ID 10020 the new outer observation at exit is closer than the old median observation 5.81 s later. Both are retained; this does not establish a junction lane change.
- **Side A.** All 13 turns used a road opening the original lane map did not label. Measure NW to SE across the *whole opening*, not across a lane or a single direction of travel. The internal keys south and north mean A and B, not measured compass headings. From [284 candidate detections](mouth-motion.csv) in six survey periods, 151 met the motion checks. The 5th-95th percentile span was 1716.7-1966.5 px. [Sustained pavement texture changes](indexed.jpg) gave 1712-2032 px. The midpoints differ by 30.4 px. These are references for observed use, not a curb survey.
- **Decision.** Require a consistent side more than 8% of the reference width away from every relevant split, including [alternate fits](mouth.csv). A 5% edge tolerance never permits a median crossing. New runs must progress monotonically along the approach by at least 0.10 approach widths and at least 0.7 times the transverse movement. No position is derived from the turn direction. Widening the ambiguity guard to 10% or 12%, or extending dwell to 0.80 s, still gives 22 paired; a full second gives 20. The number exactly at both gates is more sensitive.

## Where the evidence ends

**14/17 through, 8/9 left and 0/4 right** have paired support. Of the through movements, 10 are outer to outer. All four outer to median pairs have at least one observation more than a second away, so none establishes a lane change inside the junction.

- On the main road IDs 9, 10078 and 168 lack a stable SE-E exit side, and 10128 lacks an NW-W exit side.
- All four right turns have a clear route match but no stable side at A. IDs 154 and 214 enter near the middle; 64 and 121 leave without a long enough consistent run. Their four-sample ranges are 50.2-66.2%, 52.2-68.5%, 57.3-77.7% and 56.4-77.8% respectively. All touch the ambiguous 42-58% band. [Synchronized replay](right-turns.mp4) / [Example frame](map-check.jpg).
- In the [five other clips](opening-transfer.csv), 15/15 left turns but only 5/14 right turns supported a side at A using the four nearest samples. Where a clip overlapped a survey period, the entire period was omitted from both motion and the pavement composite. These are single-end coverage counts, not side accuracy. The guard was not retuned.

[Samples](samples.csv) contains 1,782 observed positions including context, 1,373 gate to gate (1,313 strictly between gates). No lane label is extended across the middle. The opening minimum and maximum in [transitions](transitions.csv) span all four nearest samples and the alternative reference geometries, not a probability interval. Values can exceed 1 against a narrower reference. 59/60 endpoints have all four positions inside the tested opening; ID 10068 lacks one, so its entry range is blank even though a separate stable run is available nearby. GeoJSON is WGS84, longitude first, with map attribution retained. Display animation between positions is not exported as measured data.

### Check against the images

Across 1,523 sample intervals including three intervals of context at either end, [feature motion](motion-check.csv) agreed to within 8 rectified pixels on 1,503. [Patch comparisons](patch-check.csv) supported 11 more without a flow verdict and 2 of the 3 motion disagreements (154 and 203). One disagreement under a pole (10075) and 6 uncheckable intervals remain unresolved. These tests check consistency, not independently labelled identities. [Disagreements](intervals.jpg) / Raw intermediate frames [1](evidence-1.jpg), [2](evidence-2.jpg), [3](evidence-3.jpg), [4](evidence-4.jpg), [5](evidence-5.jpg).

## Separate time and route checks

[Other clips](time-transfer.mp4) / [U-turns](u-turns.mp4) / [76 additional crossings](additional.csv) / [Map](additional.geojson) / [Positions](additional-samples.csv)

All five clips used new tracking runs with the existing rider replacement, 480 sampled frames in total. IDs are local to each clip. Maximum alignment residual was 0.787 px. Only the first two clips (110-120 and 245-260 s) were selected outside the survey and previous checks. The later clips deliberately test particular movements. This is one camera and junction, not a new-site evaluation.

**Visible position check.** In the first two clips, [142 marks](../calibration/junction_marks.csv) were made before scoring: 72 clear, 34 unclear, 36 parked. One-to-one matching used centre distance only, within 16 px. [Agreement](time-check/scores.csv) on clear marks rose from 21/72 with the old stable rule to 43/72. There were 20 abstentions and 9 unmatched, no opposite side or wrong arm. Only 5/8 clear A marks agreed. The method still labelled 8 unclear marks and no parked marks. Totals agreed at 8 and 12 px too. Marks can repeat a vehicle; they are not a census. [Individual matches](time-check/picks.csv).

**Route check.** Remove the first and last 20% of observed arc length before resampling. Match the remaining positions in order, allowing free start and end, with 41 query points against 161 reference points. Compare a straight chord, a representative observed path (medoid), every example, and a medoid with tangent direction scaled by half an approach width. Gate names and times are not matcher inputs. Exclude the query track from the reference set. A clear match requires mean cost at most 56.7 px and a lead over the next route greater than 32 px. The expected route is the observed gate pair, not independent identity truth.

| Middle 60% of path | Nearest agrees | Clear matches | Clear but wrong |
| --- | ---: | ---: | ---: |
| Original 30, chord | 26/30 | 19 | 0 |
| Original 30, direction | 30/30 | 23 | 0 |
| First two clips, chord | 13/15 | 11 | 1 |
| First two clips, direction | 15/15 | 12 | 0 |
| Outbound check, six routes | 23/25 | 14 | 0 |
| Outbound check, seven routes, leave one out | 25/25 | 16 | 0 |
| Two car clips, seven routes | 34/36 | 27 | 0 |

[Methods and trims](routes.csv) / [Outbound check](outbound-check/routes.csv) / [Six vs seven routes](extension-test.csv) / [Visual review](../calibration/junction_traversals.csv)

The two initial clips had no completed exit into A. The targeted 220-240 s check also revealed two riders returning around the median. The six-route matcher withheld both. Those two examples define a provisional seventh route, tested against earlier 0-29 and 68-90 s clips including a white car's return. The numerical check measures passage beyond a mapped link end and opposing directions, not physical curb clearance or whether a manoeuvre was legal. [Source views](reversal-survey.jpg).

### One box, two labels

[Side-by-side replay](box-pair.mp4) / [Identical coordinates](box-check/identical.csv) / [Replay totals](box-check/replay.csv) / [Crossing comparison](box-check/crossings.csv) / [Changed map](box-check/changes.geojson)

At frame 618 the same box was reported as car (0.521) and van (0.466). The blue vehicle went from ID 90 to 282. Replaying cached inputs reproduced the original 46,443 tracker updates. In a separate branch, keep the highest score only for identical coordinates when all labels are car, van, bus or truck. No overlap threshold, ID stitching, or change to the rider layer. The blue vehicle stayed on 90 for 145 consecutive samples, 110 gate to gate. All 76 previously accepted paths kept their sampled positions and gate pairs, although ID numbers can change. This branch adds one return, outside the original 30 and the 76. The [seven-route test](box-check/tested.csv) recognized both cars without using either to train the route. This is a diagnosis on these replays, not a production tracker change.

## Original exclusions, kept separate

[Audit of four exclusions](exclusion-audit.csv) / [Supplementary positions](supplement.csv) / [Separate map](supplement.geojson)

- **Three gaps.** [Video](gaps.mp4) / [Raw crops](gap-check/gaps.jpg). Track image features forward and backward through intervening raw frames. Require coherent support on both sides, agreement within 8 px, and a unique same-family box near both predictions. Run the local detector at native 1280 and on a 640 crop enlarged to 1280. Keep the strongest observed centre, not an interpolation. IDs 100 (frame 10364, 0.649) and 10021 (10184, 0.637) pass. ID 10101 (10292 and 10298, 0.345 and 0.281) stays open: neither score reaches 0.35.
- **Negative controls.** Hide one and two middle samples on each path and repeat with the nearest other same-family successor. The [first check](gap-check/results.csv) accepted 55/60 true sequences but also one swapped successor. Vetoing competing centres within twice the 8 px radius left 52/60 and no swaps. On [76 separate paths](gap-check/separate/results.csv) the revised check accepted 74/76 single and 75/76 double hides, and 0/152 swaps. For the 224 accepted positions, median difference from the hidden tracker centre was 0.506 px, maximum 7.402 px. These are dependent trials against tracker positions, not physical ground truth. [All three withheld trials and the largest accepted error](gap-check/separate/heldout-issues.jpg): ID 10013 had one weak proposal and 141 had conflicting proposals in both tests.
- **Exit B.** [Replay](side-b.mp4) / [Headings](exit.csv) / [Width sensitivity](exit-widths.csv). The original continuous A to B passage (10069) had only one outward heading, 194.8 degrees. A car in the 68 s clip gave 200.3 degrees, 5.5 degrees away, retaining the through classification. Two opposite-direction passes were not used as outbound evidence. This corroborates direction only, not a B lane or a repeated full A to B route. The shape matcher still abstains.

## Replaying locally

The saved outputs are the evidence. This experiment depends on the local video, offline EDNet TensorRT engine, artifacts/pybench/trtIntersection120/summary.json, existing [road](../road-flow/README.md) and [approach](../approach-flow/README.md) data, and the saved manual review CSVs. The tests read these fixtures without rerunning the detector. From [calibration](../calibration/):

~~~powershell
rtk proxy ../../../artifacts/pybench/env-3.12/Scripts/python.exe -u -m unittest check_traffic
~~~

For a fresh build use the same command prefix through -u with each line below in its own process. Use an empty experiment output destination in a separate working copy; some collectors and encoders refuse to overwrite evidence. Do not combine collection and replay, or detector and comparison processes.

~~~text
junction_geometry.py junction_views
junction_geometry.py junction_views --survey
junction_geometry.py junction_paths
junction_geometry.py junction_motion
junction_geometry.py junction_gates
junction_trials.py junction_verify
junction_geometry.py junction_patch
junction_evidence.py junction_transfer --collect --panels
junction_evidence.py junction_transfer --replay
junction_evidence.py junction_transfer --stress --collect --panels
junction_evidence.py junction_transfer --stress --replay
junction_evidence.py junction_transfer --returns --collect
junction_evidence.py junction_transfer --returns --replay
junction_evidence.py junction_checks
junction_evidence.py junction_routes
junction_evidence.py junction_routes --stress
junction_trials.py junction_review
junction_trials.py junction_review --returns
junction_evidence.py junction_novel
junction_evidence.py junction_checks --opening
junction_geometry.py junction_map
junction_evidence.py junction_boxes
junction_evidence.py junction_compare
junction_films.py junction_exit --video
junction_evidence.py junction_holes --inspect --detect --score
junction_evidence.py junction_holes --extra --inspect --detect --score
junction_trials.py junction_audit
junction_trials.py junction_audit --diagnostics
junction_trials.py junction_audit --video
junction_video.py
junction_films.py junction_right
junction_films.py junction_transfer_video
junction_films.py junction_box_video
~~~

The companion CSVs map video segments to source frames. The short presentation excerpt, run from this directory after making the full videos:

~~~powershell
rtk proxy ffmpeg -v error -n -i close-ups.mp4 -i u-turns.mp4 -i box-pair.mp4 -filter_complex "[0:v]trim=start_frame=38:end_frame=115,setpts=PTS-STARTPTS[a];[1:v]trim=start_frame=51:end_frame=131,setpts=PTS-STARTPTS[b];[2:v]trim=start_frame=229:end_frame=302,setpts=PTS-STARTPTS[c];[a][b][c]concat=n=3:v=1:a=0,fps=15000/1001,scale=768:432:flags=lanczos,setsar=1[v]" -map "[v]" -an -c:v libx264 -threads 3 -preset slow -b:v 168k -maxrate 185k -bufsize 195k -movflags +faststart highlights.mp4
~~~
