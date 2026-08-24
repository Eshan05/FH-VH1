# Baner Road | Eastbound continuity

[Smoother replay](playback/stable.mp4) |
[Before and after](playback/compare.mp4) |
[Exact-centre replay](playback/road.mp4) |
[Display checks and limits](playback/README.md)

The native-rate versions in playback/ are for viewing, not analysis.
The white-centred marker follows a visual point on a previously reviewed
coach. The exact-centre version keeps all measured positions at sample
times. Neither version fills in missing detections. The original sampled
films and measurements below remain the evidence.

[20-second highlights](result/highlights.mp4) |
[Full road](result/road.mp4) | [Six close-ups](result/stops.mp4) |
[All 14 interruptions](result/cases.mp4) | [Chapter times](result/chapters.csv) |
[One rider, four original IDs](result/rider.mp4) |
[Slow traffic on the lane arcs](result/queues.mp4) |
[Source and experimental protocol](../../calibration/continuity_protocol.md)

This is an **offline** L4 experiment, not a replacement for L1/L3. All
coordinates come from either a real saved tracker sample or a recoverable
detection on the source frame. Association can change an ID, not a centre.
The map starts a separate piece whenever a time is missing. No fitted
position, smoothed point, optical-only centre or straight-line estimate fills
a hole. The camera crop in the films can pan through a hole.

Use **result/** for the current evidence. The other directories are controls
and rejected or intermediate experiments. In [the six cases](result/stops.csv)
the first row of the timeline shows the preceding reviewed pass, not the
original tracker. At 0:00 the three-wheeler returns under the same ID;
0:08 the white car stops by the coach; 0:22 the red-shirt rider separates
from another rider; 0:37 the stationary turquoise rider stays visible;
0:41 the yellow-shirt rider is lost. [The 14-case film](result/cases.mp4)
instead compares against the **original** left-line IDs.
The highlights cut shows the full approach, [the sign](result/sign.mp4)
and the slow groups in three separate intervals, then holds frame 11954.
The uncut films retain the original sampling rate and chronology.

## What the left line sees

The comparison uses the [same original replay](../README.md), frames 9890
through 11966 inclusive (347 samples, every sixth frame at 30000/1001 Hz,
about 69 seconds), *not the entire recording*. Positions on the left approach
are included even if the vehicle never reaches the junction. In the road
film, the top view is the entire surveyed NW-E link, the middle follows the
left-line cohort across the road, and the bottom shows all four surveyed
corridors plus qualifying continuous junction paths. The map is registration
against this camera, not a second independent measurement.

* [Crosswalk](result/crosswalk.csv): 47 old IDs at the left entry match
  46 new ones at the same frame. The original 587 and 599 were two labels
  on one white vehicle. Nine track numbers changed; all matched within
  5.24 rectified pixels. A track number is local to its replay.
* [Entry outcomes](result/entries.csv): of these 46, **38** were still
  observed at the cutoff without a qualified exit, **2** reached the far
  section, **4** turned off, **1** returned, **1** ended early. "At cutoff"
  does not mean "reached destination". These are mutually exclusive
  outcomes. The separate cutoff flag can also be true after a crossing.
* [Trajectories from the left](result/map/entries.geojson): 7,683 actual
  positions on 81 pieces; 31 of 46 IDs have no missing samples from the
  entry frame through their last observation. The 98 missing times in 35
  breaks exclude all the time **after** a premature loss. A longer
  recovered identity can have *more* holes than an ID that was lost early.
* [All positions](result/map/positions.csv): 8,886 assigned to NW-E on
  119 IDs, including those that started in frame. The half farther from
  the junction contains 4,057 observations on 83 IDs with 5 to 19 present
  at every one of the 347 times. Neither ID count is a vehicle census.
* Blue car 169 is present at every sample across the two section brackets,
  including a redetection at 10802. Rider 10197 (old left-line ID 10205)
  reaches the far line. The rider film begins before the entry line;
  258/261 samples are present. Frames 11138, 11144 and 11228 remain
  unobserved. Frame 10508 now has a corroborated detector position.

## Position-first evaluation

The [manual marks](../../calibration/continuity_marks.csv) were recorded from
unlabelled images before association experiments. At each end of a pair, take
the closest motor centre within 12 rectified pixels, **without** class or ID
preference. The seed is near the break; targets are 1, 3 and 5 s after the
original last sample. Do not score three obscured targets. For the
[other five clips](../../calibration/continuity_separate.csv), each of 36
bodies has two targets. The cameras, calibration and site are not independent.
These are diagnostic comparisons on selected cases, not full-film accuracy,
recall or a blind test.

| Stage | Same ID / 39 | No gap / 39 | Other clips / 72 | No gap / 72 |
|---|---:|---:|---:|---:|
| [Original](boxes/pairs.csv) | 3 | 3 | 57 | 56 |
| [One label per identical box](boxes/pairs.csv) | 6 | 6 | 57 | 56 |
| [Reviewed](reviewed/pairs.csv) | 34 | 15 | 60 | 56 |
| [Traffic and stops](traffic/pairs.csv) | 36 | 15 | 60 | 56 |
| [Corroborated views](result/pairs.csv) | **37** | **18** | **60** | **56** |

"No gap" is a subset of "same ID": every scheduled sample between the
two marks is present. It does not mean every physical video frame was scored.
The three original successes are from the closer, overlapping ID 10267
near the old 10189, not a continuation of the original entry number.
The film compares *entry* numbers and the checkpoint bar reports the
new position-based match. Current seeds all agree with the independent
entry crosswalk. No two marked subjects claim the same ID at 12 px.

[All marks and distances](result/landmarks.csv): at 8/12/16 px the early
set has 33/37/37 matches; the other windows have 57/60/61. At 12 px, 12
of the 14 affected bodies matched every visible target. The two misses
are the one-second checks for the three-wheeler at the sign and the
yellow-shirt rider. The latter, ID 10368, is
the only premature ending, at frame 11780 beside a coach. On the other
windows two pairs disagree in identity and ten lack a match.

## Why the changes were separated

1. [Box replay](../../calibration/continuity_base.py) first reproduced
   46,451 raw FastTrack updates, then excluded 6,977 alternative labels
   attached to 6,647 identical four-wheel boxes. The rider trial uses
   separate observations. This is not a general suppression by proximity.
2. Motion alone continued 21/39, and ordering the observations helped.
   One wrong middle and three shifted substitutes passed motion. The
   [guarded version](guarded/links.csv) combines strict two-way checks
   with motion and a visual veto. It kept 146 links and 31/39 early pairs.
   [Artificial splits](challenge/decisions.csv) retained 2,571/5,423
   middle positives and 4,726/9,816 shifted positives. No corresponding
   substitute survived. Overlapping tests are not independent trials.
3. [Fresh detector evidence](measured/provenance.csv) required a real
   box, at least four persistent features from each end, agreement within
   12 px, score at least 0.35 and no competing track within 24 px.
   The short-gap trial recovered 29 of 91 candidate samples, versus two
   from cache alone. It recovered 197/218 artificial omissions, worst
   error 8.94 px. The longer bridge recovered all 15 missing times for
   the white vehicle behind the coach, none of nine for the three-wheeler.
   Only 18/57 hidden long-gap positions passed. No substituted endpoint
   produced a position. A separate optical-only trial is not in the map.
4. [Stopped riders](arrival/decisions.csv): appearance alone let through
   19 alternate labels. Requiring a recent arrival before a chain of
   restarts, and checking nearby alternatives, admitted 5 actual links,
   71/1,662 artificial continuations and 0/387 substitutes. Repeated
   co-moving footprints are handled separately: [nine pairs](reviewed/footprints.csv)
   reviewed against the images, with [172 simultaneous alternatives](reviewed/alternates.csv)
   omitted only while the better-supported track was present. In the main
   window these include 135 coach and 19 motorcycle samples.
5. [The three-wheeler](neighbours/supplement.csv) reappears between the
   same observed leading and trailing cars. Compact appearance alone passed
   53/753 nearest alternatives. Both the competing patch comparison and
   the traffic constraint are needed for this new rule. **None** of the
   [750 midpoint positives](neighbours/tests.csv) had both neighbours.
   Searching other times found [193 suitable control intervals on 41
   other IDs](neighbours/pack-check.csv), all in the busy main clip.
   129 intervals on 30 bodies survived; no substitute did. This supports
   a link, not a measured position behind the sign. Preserve the conflicting
   detector classes and the short ambiguous motorcycle label in the gap.
6. [Initial dwell test](dwell/decisions.csv) passed three substitute IDs;
   all were short overlapping labels. Held back. [Requiring departure](departure/decisions.csv)
   instead checks real movement on both sides, persistent corner paths
   and agreement with the measured offset between endpoint patches. It
   passed 464/926 artificial gaps and selected three restarts. Of 1,024
   substitutions plus 233 additional moving alternatives, none passed;
   **only 11** had movement on both sides and were inside the search
   radius. The independent detection-series rule added seven weaker
   cached boxes for the stopped turquoise rider, including six consecutive
   observations through EOF. No new ID starts from weak boxes.
7. [Second detection check](reobserve/retile-12-decisions.csv) on the new
   restarts recovered 13/57 actual missing positions, 55/56 hidden ones,
   no substitutions. The white car was visible without a reliable detector
   centre for much of its second stop. Do not silently bridge it. The
   [source ledger](result/provenance.csv) distinguishes repeated cached
   observations from the high-confidence redetections.
8. [Quarter-turn trial](views/decisions.csv): reran 1,004 tiles on 251
   frame/subject combinations: all 110 remaining missed samples, 110
   observations hidden on 40 separate bodies from the five other clips,
   and 31 times after the final loss. The standard view recovered five and
   the two-vote rule recovered 13; the latter is **not** a superset. The
   median error on accepted hidden samples worsened from 1.31 to 1.97 px.
   [Tighter quality check](views/quality.csv), selected after inspection:
   require the chosen detector centre to be within six pixels of each
   direction of flow. Twelve new positions, all on motorcycles, and 49/110
   hidden positions passed. Median and worst error on those 49 were 1.75
   and 5.23 px. No substituted endpoint passed. The excluded candidate
   shifted a truck centre by over eight pixels. [Terminal visibility](views/visibility.csv)
   found no motorcycle box in a 16 px radius of the last position of
   10368 in any of the four crops at any remaining sampled time. This
   is not proof that the rider left. The original and every alternative
   share the footage; rotations are not independent measurements.

## Map layers

* [Timed road traces](result/map/traces.geojson) include every piece
  touching the surveyed surface, a nearby mapped corridor, a left-line
  entry or a measured junction path. They are not all lane assignments.
  [Positions](result/map/positions.csv) also retains off-network points.
  The key is track_id plus source_frame within this clip. The observed_id
  is the raw post-box-control identity, absent for detector additions.
* [Surveyed segments](result/map/links.geojson) are split at links,
  measured lanes, evidence types and gaps. The map direction is metadata;
  motion is a separate signal. Conflicts do not receive a lane. Near-link
  hints outside the survey and unpainted traffic streams are not lanes.
* [Continuous desire lines](result/map/movements.geojson) on the main
  window: 79. [Six-window comparison](result/against-original/comparisons.csv)
  preserves all 151 original routes at their original times and centres
  (75 main, 76 others). Six more qualify, four here and two near the
  start of the recording. Eight unlabelled crops per added path were
  checked by eye, including the blue car and the U-turn. These paths
  require unbroken observed gate-to-gate movement; a linked ID alone
  does not qualify. A single ID may have multiple map pieces.
* [Per-lane samples](result/map/lanes.csv) and [slow groups](result/map/queues.geojson)
  use the existing measured lane arcs on NW-E, not every link. At 347
  times and two lanes there are 694 lane rows. Of 6,962 measured lane
  assignments, 6,209 have basis 'paint' and enter those metrics. Another
  753 have basis 'paint end' and are not extended into the queue axes.
  247 groups at 190 samples are repeated snapshots, not 247 different
  queues. The [group table](result/map/groups.csv) reports spans between
  outermost **centres**, not bumper-to-bumper extents. Eligibility is for
  car-size vehicles with a moving history. The existing model scale is
  16 rectified px per metre. Speeds and spans are estimates; a coordinate
  round trip is not a surveyed physical error bound.

## Visible slow traffic

The [lane film](result/queues.mp4) shows every original slow group in
gold. Green brackets require two supported visible ends on the measured
lane arc and image motion consistent with low speed for every member.
With simultaneous groups on a lane the table describes the one with the
longest centre span. The [full table](result/bodies/checked.csv) includes
the others and the reason for each missing extent. No group was redefined.

* At the [largest supported span](result/bodies/peak.jpg), frame 11954,
  nine centres on the outer lane span 49.34 m; the apparent bodies run
  from station 1.11 m to 58.71 m, **57.60 m** on this projection. The tail
  is close to the survey limit. Two further cars, 624 and 662, are visible
  behind it but lack a measured lane; neither counts. This is not a
  stop-line distance or a claim to see the entire queue. The longest
  supported median-lane span is 24.66 m.
* At the last sample, frame 11966, the same nine centres span 49.63 m.
  Image motion supports only eight. The front vehicle's two halves agree
  with each other but differ by up to 13.69 px from its tracked centre
  displacement over the preceding second, beyond the 12 px limit. No
  visible span is published for this group. The last frame and the
  supported peak are **not** interchangeable.
* [Timed geographic spans](result/bodies/checked.geojson) cover 178 of
  247 group snapshots at 152 times: 122 outer, 56 median. Of these, 82
  approach at least one survey limit. The other 69 lack a clear end (52),
  extend outside the lane (7), lack motion (7), or disagree on speed (3).
  [Timed lane axes](result/bodies/lane-times.geojson) contain 694
  frame-lane features, including empty observations and null speeds.
  Join [individual measurements](result/bodies/measurements.csv) to
  map/positions.csv on source_frame and track_id. Speed fits use seven
  samples centred on the observation, or six trailing samples at a piece
  end. Distances use station along the measured axis.

### Checks on images, not another set of IDs

1. Replayed 46,437 post-collapse tracker observations to recover the
   exact [tracked boxes](result/bodies/boxes.csv) rather than choosing a
   nearby detection. Of 738 group-member observations, one redetection
   had no such box. Its centre remains valid, not an exterior estimate.
   The earlier [paired edge method](../../road-flow/README.md) takes the
   lane-axis chord and a separate colour step on original video. No
   expansion when the steps disagree, are clipped or leave the lane.
2. [Marks](../../calibration/continuity_ends.csv) for one peak per
   distinct membership after the short replay: [1](result/bodies/ends-1.png),
   [2](result/bodies/ends-2.png), [3](result/bodies/ends-3.png),
   [4](result/bodies/ends-4.png). The [comparison](result/bodies/audit.csv)
   has 40 paired estimates for 42 readable ends, with 4 more too ambiguous
   to label. On the same 40 ends, median absolute differences were 7.02
   inspection px for the box, 6.50 for the edge, and 2.29 paired (90th
   percentile 4.59; maximum 8.0). These tiles use 24 px per model metre.
   A caution: the automatic method still accepts two group samples whose
   rear was ambiguous by eye at 11504 and 11558. Neither is the peak.
   Measurements are apparent outlines, not ground-truth bumpers.
3. For [central image motion](result/bodies/flow.csv), compare registered
   bidirectional feature motion over five consecutive increments (1.001 s)
   to 5 km/h. Of 247 groups, 229 agreed, two exceeded the threshold and
   16 lacked a full measurement, all involving the long white vehicle 353.
   Intersecting that check with complete outlines gave [170 supported
   snapshots](result/bodies/spans.csv) before the further motion tests.
4. On 4,306 eligible observations, [fixed patches](result/bodies/textures.csv)
   and [texture-ranked patches](result/bodies/selected.csv) each supported
   only two of the 16 missing motions. Instead, test [distributed corners
   on both halves](result/bodies/distributed.csv) for the entire second.
   With central motion available for comparison, the three approaches
   respectively produced 2,693, 2,732 and 4,055 paired checks; their
   decisions at 5 km/h differed from the central one 24, 19 and 14 times.
   This is agreement on the same footage, not independent speed error.
5. Require both halves to be at most **4 km/h** for otherwise missing
   motion. Of 810 guard passes with central evidence, none exceeded
   5 km/h centrally. Keep all speed conflicts out, including one additional
   borderline case on 131. [Nine additional checks](result/bodies/members.csv)
   on 353 passed, including frame 11954 (39 persistent corners per half,
   0.27 px worst half-to-half disagreement, 10.74 px to the tracker).
   Net: 170 - 1 + 9 = 178. These decisions were developed here; they do
   not establish generalization to other sites, days or cameras.

## Local workflow

All scripts are in [calibration](../../calibration/). Use the project's
artifacts/pybench/env-3.12 interpreter and that working directory. This
directory is a retained experiment, **not** a clean replay destination.
Detector runs require the original video, registration and model caches;
the integrity checks do not run the detector. Some producers refuse to
replace an existing result, others reuse cached work. Keep a distinct
experiment directory for a changed protocol.

1. From the completed eastbound and junction windows, use continuity_source
   with 'all' for unannotated review copies. The two manual CSV files are
   evaluation inputs only. Never run inference on inspection JPEGs.
2. The remaining names here abbreviate continuity_NAME.py. Run boxes,
   score, motion, order, pixels, challenge pixels, guard strict guarded
   challenge. These last two scripts take arguments. See the protocol
   for their failure criteria. Keep rejected galleries separate.
3. Long (collect score), spaced, centres, gaps (flow retile), bridge
   (flow retile), optical, stop and arrival produce the inputs for final.
   Run overlap before reviewed. Then neighbours, packs, dwell, departure,
   reobserve (flow retile) and traffic. Script names are lowercase.
4. From traffic/, continuity_evidence.py continuity_views flow crops records motion and the
   four rotated views. Run continuity_visuals.py continuity_votes then continuity_evidence.py continuity_result.
   The latter checks the effective positions and crossing geometry.
5. Map, road overview and cases default to the earlier reviewed result.
   Run each with --result for the current revision. For continuity_visuals.py continuity_stories
   and continuity_render.py continuity_film pass result as the positional argument.
6. [Body measurements](../../calibration/continuity_physical.py): separate
   invocations of inspect, boxes, observe, report. Keep the manual marks
   as evaluation inputs only. [Texture comparison](../../calibration/continuity_physical.py):
   controls, collect, adaptive. [Distributed motion](../../calibration/continuity_physical.py):
   collect, export. [Lane film](../../calibration/continuity_physical.py):
   --preview, then no argument. The highlights use zero-based frame ranges
   [79,107) of road, [346,385) of cases and [324,345) of queues, with a
   12-frame final hold. The sign film is the cases excerpt alone.
7. [Read-only checks](../../calibration/check_traffic.py) from calibration:
   `-m unittest check_traffic check_elevation`.
   These cover the retained measurements, map geometry and video decoding;
   they do not re-run the detector or certify physical accuracy.
