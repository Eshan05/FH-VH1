# Network pass | before fitting

Question: which **observed** journeys can we support on both adjoining roads,
and how much traffic can we describe without claiming invisible lanes?
Offline, Intersection. Keep the 91.72 m projection, source video, previous
exports and trackers unchanged. Use the six cached windows in continuity/result.
The primary comparison is the same 347 instants, not a claim for both recordings.
A posture, direction or vehicle class must never be inferred from its track number.

## Controls

* Reproduce the 79 main and 78 other gate pairs with exact clocks and
  coordinates. Count a measured leg only if the continuous piece has a
  same-road assignment on the corresponding side of its gate. The old 38/37/4
  (both/one/neither) is coverage, **not accuracy**. A route name alone or a
  four-frame crossing of the gate used to select it is not independent evidence.
  Publish the old measured result, extra road evidence and gate-only cases apart.
* Do not lower detector thresholds. Recheck the previous supplement against
  neighbours at the same timestamps on this run; require both brackets, the
  actual detection, >=0.35, spatial agreement and a clear 24 px exclusion
  disk. Keep the unsupported hole open. Negative controls: displaced anchor,
  competing centre and no second bracket. No interpolation in any measurement.
* Match side roads by network topology and observed motion in their corridors,
  not nearest-road snapping. Compare the OSM prior with an offset estimated
  using different time windows; never fit B to the main clip. Check each
  branch in both directions and leave unsupported side positions blank.
  The previously reviewed B passages and A-to-B trajectory are diagnosis
  cases; B is **not** an independently validated lane or a common route.
  Reuse the earlier A opening fits with overlapping folds omitted.
  Test a held-out time for the sign and check every additional path on video.
* At stops and near piece ends compare the old centred difference with
  time-local evidence on the same piece. Do not call a stopped vehicle
  eastbound by looking up the map. Retain conflicts. Check on independently
  reviewed trajectories and at artificially truncated ends. No ground-contact
  correction from guessed vehicle heights: quarantine lateral assignments
  sensitive to the optical ray/plane assumption as a separate diagnostic.
* Keep actual paint distinct from two traffic streams, and both from a
  geometric half. Use the published cross sections, KDE controls, guarded
  borders and separately labelled 187/317 s picks. Compare paint-only,
  projected split and the most conservative choice. No centre-side labels
  promoted to literal lane changes. Check group and empty row totals by
  joining back to the ground observations.
* Preserve the earlier 247 group snapshots and 178 supported body lengths as
  a control. Compare whole-ID class veto, robust class and all-motor traffic.
  Use the same speed (5 km/h), time (1 s) and maximum spacing (10 model m);
  require a history of movement on an unbroken piece. Keep longitudinal
  grouping distinct from stationary peers abreast. Review mixed groups and
  uncertain boundaries on real images. No unseen head or tail, no claimed
  distance to a stop line. Never attach old body ends to changed membership.
* Show every accepted crossing on its own clock and group by directed
  origin and destination. Representative lines must be actual observed
  journeys. Separate singletons, stable routes, map-only diagnostics, raw
  detections and gaps. Verify times, geographic round trips and film decodes.
  Never add per-window track IDs to obtain a vehicle count.

## Why these comparisons

- [Newson & Krumm](https://www.microsoft.com/en-us/research/publication/hidden-markov-map-matching-noise-sparseness/)
  motivate using sequences rather than independent nearest roads. We already
  have registered imagery; use bounded runs, not a GPS noise model or a
  Viterbi path that would force missing connections.
- [Wang et al.](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w35/Wang_Robust_and_Fast_Vehicle_Turn-Counts_at_Intersections_via_an_Integrated_CVPRW_2020_paper.pdf)
  motivate spatial rather than dwell-weighted route sampling. Reuse the
  observed medoid instead of clustering different endpoints.
- [Lane mapping survey](https://www.mdpi.com/2071-1050/11/16/4511)
  describes both image features and trajectory density. The [local tests](../approach-flow/README.md)
  rule out treating every density peak as a marked lane.
- [SUMO E2](https://sumo.dlr.de/docs/Simulation/Output/Lanearea_Detectors_%28E2%29.html)
  distinguishes speed, time and spacing; the [mixed traffic literature](https://link.springer.com/article/10.1007/s40534-016-0113-7)
  and the local film motivate retaining small vehicles. These are observable
  slow groups, not a simulation or certified jam lengths.
- [Drone trajectory projection](https://www.mdpi.com/2072-4292/17/3/407)
  motivates testing height sensitivity rather than identifying a box
  centre with a tyre contact point. Keep the [accepted fit](elevation.md).

## Follow-up after the first branch run

The pre-existing gates and independent B offset added one movement before
the two supplement transfers. On the main run many A exits end near the
ROI boundary; the old mask is evaluated on box bottoms, not centres. Test
one extra native detector crop per sampled image centred on a registered
side road. Compare retained evidence inside/outside the prior mask. Use
the same local engine, no new weights. Only extend the free end of an ID
on consecutive samples, after verifying the existing overlap. Require
unambiguous actual centres, compatible families, >=0.35, no competing
track, motion consistent with the arm and no connector renaming. Do not
splice through an occlusion or a parked vehicle. Use hidden outside anchors
and swapped/missing endpoint checks; inspect fresh evidence on raw video.
This is a diagnostic on a known failure, not a held-out location.

The B road had only four eligible ends on the primary clip and none on the
other clips, so check those four as well. Use the identical detector,
overlap, optical and competition rules.

## Mixed groups | before checking new body ends

The mixed calculation splits some large-vehicle lines where it cannot
resolve a passing or straddling rider. Keep that conservative grouping AND
the original large-vehicle comparison. The two are alternatives, not
additive. The initial mixed result on the main window has 236 snapshots;
121 can reuse the exact same already checked group. For the rest test
fresh, current-frame physical cues rather than adding a vehicle length
or carrying an old bound forward. Require a unique compatible raw box near
the centre (>=.35 confidence within 8 rectified pixels), a current image
edge consistent with its longitudinal chord, and independent, reversible
motion of every member over a second. Test the method against the same
members of the old checked groups and the saved visual endpoint picks.
No extrapolation through the missing paint or beyond a section end.
Never reverse an existing explicit motion conflict. Keep the source of
every length. Changes to a group's endpoints need new observations; a
nearby checked group is not a measurement of the new group.

## One-ended passages

An inspection of the exported assignments found moving pieces with only one
qualified gate. Ending the overlay exactly at that gate discards visible,
unassigned positions inside the intersection. Test an additional, strictly
weaker layer: follow contiguous, actual observations into the polygon between
the registered portals, forward from an inbound screen or backward from an
outbound one. Stop at another screen, the first gap, the edge of the polygon,
a rejected direction, or a return through the same screen. Require motion
into the junction, not merely presence near an opening. Never use this to
name the far arm, assign a lane or increase the movement or queue totals.
On complete trajectories hide the far screen and measure which remaining
leg can be recovered; run the opposite-time test too. Review the longest
examples. Draw context separately from measured links.
