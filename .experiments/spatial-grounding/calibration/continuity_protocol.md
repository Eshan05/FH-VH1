# Eastbound continuity | plan before running alternatives

Scope: offline L4 evidence. Freeze the 347 source samples, EDNet output,
registration, road map, L3 tracker and previously published experiment layers.
The unit is a visible vehicle, not an increasing count of lines. Audit the 14
early-ending left entrants without defining success by arrival at the junction.
Keep uncertain judgements, false joins and missing positions visible. Do not
assign a lane under occlusion or report speed from the assumed metric scale.

## Why these trials

* The [original report](../eastbound/README.md) includes a car with two labels
  on the very same box, and several riders with nearby, non-identical boxes.
  First rerun the unchanged FastTrack input. Only after reproducing all raw
  rows, apply the previously isolated [one-geometry rule](junction_evidence.py).
  Check every crossing against the original, not just counts. IDs can change.
* [StrongSORT](https://arxiv.org/abs/2202.13514) separates missing associations
  from missing detections. [ByteTrack](https://arxiv.org/abs/2110.06864)
  motivates not throwing away weak boxes indiscriminately. Inspect **all**
  cached rider observations, not only those that form a triple in motion_rule.
  Neither paper establishes a safe way to link local traffic on this camera.
* The [I-24 reconstruction work](https://arxiv.org/abs/2212.07907) uses global
  trajectory reconciliation. Before considering global reassignment, test
  whether the source pixels resolve local conflicts. At a queue, motion alone
  cannot distinguish two riders creeping along together. Compare motion-only
  with local image agreement in both directions, following the principle of
  [forward-backward validation](https://dspace.cvut.cz/entities/publication/4f34fd8a-dffe-4857-96c2-42ed3d5a8449).
  Keep proposals separate, require exclusivity and prefer no answer over an
  unsupported identity. No appearance training, manual links or interpolation.

## Evaluation

1. Development: inspect registered source images through all 14 previous stops,
   before trying a new association or filtering method. Mark approximate body
   centres by eye, before the break and 1, 3 and 5 seconds later where visible.
   Additional markers may describe a specific occlusion or ambiguity. Do not
   infer a reference centre inside an obstruction. These are diagnostics, not
   blind or independent-person ground truth; the original stops were seen.
2. Separate checks: make new rider correspondences on unlabelled images from
   the five other previously collected clips. Include vehicles beside each
   other, non-motorcycles, the sign, and the opposite direction where possible.
   Do not feed visual marks or outputs from either evaluation to the algorithm.
   Pair by image position without knowing a predicted ID, in each clip alone.
   Score supported same-ID pairs, missing/fragmented pairs and wrong matches
   separately. Report a distance sensitivity check and flag close competitors.
   Inspect the failures. Preserve reference errors or exclusion reasons.
3. For roads, compare original vs proposed movement paths by frame and centre
   using the existing junction comparison; challenge local joins with nearby
   wrong successors and leave protected positives intact. An improved endpoint
   count alone is not an adoption criterion. Keep a provenance table and raw
   paths. Split geometry at missing times. A reappearing ID is not proof that
   its position was measured while it was obscured.
4. Use the exact same frozen samples and probes in each comparison. Use no
   scene-coordinate thresholds, timestamps, numeric track IDs, target classes
   from the labels or frame-dependent fixes in candidate generation. A targeted
   evaluation subset or displayed example is not a detector input. The five
   windows and the primary replay are all one camera. No general recall claim.

### Manual references, frozen before first replay

* [14 early IDs](continuity_marks.csv): one body-centre mark near each last
  observation, followed by three target times. Missing x/y means the body is
  partially hidden at that target. These are same-reviewer visual checks, not
  precise centroids. Use the original ID for a **separate** extension test,
  but never require the new tracker to allocate the same number.
* [36 other bodies](continuity_separate.csv) on the five other clips. Three
  marks per body. They cover adjacent riders, sign crossings, westbound traffic
  under shadows, moving cars and three-wheelers. These fresh marks were made
  without tracker overlays. The clips have been used for other L4 tests, so
  they are time-separated from the 14, not a new data set.
* Primary check: for each endpoint find the nearest observed road user within
  12 rectified px (also score 8 and 16). No ID, side or appearance filter.
  Record a missing endpoint if none. Compare the seed with each target, not
  just the two most favourable frames. A different ID can be a split or a
  mistaken match. Flag different candidates close to a mark; visually inspect
  discrepancies, consistency over all anchors, and possible ID confusion
  between different marked bodies. If a chain is connected but has gaps,
  report that separately from uninterrupted measurement.

## First association test, after box-only control

Measure on the existing road-plane projection (16 px/model-metre) rather than
raw perspective; keep the camera fixed. Compare finite differences from real
samples near each end, not a propagated Kalman state ([OC-SORT](https://arxiv.org/abs/2203.14360)).
The limits below are test choices, not accuracy claims. Compare to frozen boxes
before adding any pixel checks.

* One ID must start and end strictly before its successor. Require the final
  and first three samples respectively to be contiguous. Use at most five
  contiguous samples per velocity. Reject weak or opposing motion.
* Rider overlaps: require every common centre to be within 1.25 model metres
  and less than 0.4 laterally. The entire overlap is checked. Do not discard
  whole trajectories by box IOU. Choose a switch at an observed time using
  local acceleration only. Never average two centres or bridge a missing time.
* Time gaps: at most 12 missing observations, a 2.4 s unmeasured interval.
  Compare the actual separation to each velocity and to their mean; allow
  longitudinal acceleration but limit lateral mismatch to a fraction of a
  vehicle width. Distinguish riders from larger bodies; the latter can change
  class. Reject if either endpoint has multiple plausible partners.
* Controls on separate clips: split contiguous tracks around the middle at
  several gap sizes. Compare the true successor with the nearest different
  same-family track that has the required contiguous context. These are
  tracker consistency controls, not independent manual truth. A positive
  swap is reason to withhold an unsupervised rule until checked. Preserve
  every motion-only result when comparing additional safeguards.

### Follow-up after the motion-only comparison

Three substituted successors passed at 12 missed samples and none at 0, 1,
3, 5 or 8. These were only *selected* lengths. Limit the next comparison to
eight missing samples and test **every** in-between length, not just these.
Several apparent competitors are shortcuts skipping over the same moving
object. Prefer overlapping evidence before time gaps; remove a shortcut A-C
only when A-B and B-C are both candidates, with cuts in chronological order.
Require exclusivity again on the remaining endpoints. Save this variant
before comparing appearance. No relaxation of the spatial or class guards.

Separate visual trial: compare source colours and texture in the same
rectified frame, from three adjacent observations at each end of each
candidate. A rider centre can sit over its head or rear; allow a modest
offset for patch comparison. Check both directions. If an obscurer prevents
image support, do not turn linear extrapolation into a position. Inspect
actual same- and different-successor results, including overlaps and adverse
controls. Leave the original trajectories and earlier comparison intact.

### Pixel veto and a new challenge

The full sweep through eight missing samples left one motion-only impostor at
seven. All four wrong successors accepted by either earlier trial had a best
patch score below 0.5. Conversely several plausible sign crossings had no
two-way matches at all: the sign and passing vehicles dominate the edges of
small patches. Check two alternatives without generating extra motion links:

1. Strict: require two forward/backward votes on non-reused endpoints.
2. Guarded: require those votes beyond one second missing; at shorter breaks
   reject even a motion link if its best patch score is below 0.6. A surviving
   single cue is not proof. Report these separately. For both versions require
   at least one side of the link to move two model metres (32 px) over its
   observed span, to avoid joining wobbling boxes on static background.

Stress both with fresh split locations at one and two thirds, all missing
lengths from zero through eight, on the five separate clips. Exclude duplicate
and midpoint trials. Challenge every plausible wrong successor with a five
sample window, including alternatives that are not the closest to the true
target. Keep trials on neighbouring frames distinct from independent vehicles.
The artificial five-sample lengths cannot test full-track displacement, so
omit that veto on these controls. Do not use identity labels in the filter.

### Missing samples are a different experiment

Guarded linking changes which identity is present; it does not fill a gap.
On **every ID crossing the left survey section**, first test holes one to
five samples long. Use the original video at its native clock and the existing
[flow](junction_geometry.py) and [two-sided gap checks](junction_evidence.py).
Test on one midpoint hole per eligible longest continuous piece (cycle through
lengths 1 to 5) and on the closest wrong successor of the same size family.
Score displacement on the hidden observations. Cached proposals must be
actual detections, with a .35 minimum score, not a Kalman or LK prediction.
Retest with the existing two-scale detector centred on the *prior* point if
the weak or absent boxes warrant it. Never use a manual marker for the crop.
Require both ends to have at least four consistent image features, agree
within 12 pixels, and independently land within 12 pixels of the detection;
reject other active tracks inside 24 pixels, rival proposals and collisions.
Report partial vs full gaps and show misses on the film. The controlled
holdout hides observations from the position test, not from ID generation.

### Longer, visually supported restarts

Two early terminations have a missed penultimate sample. Both restart as a
different or unstable class and the queue changes speed. Retain the short
experiment unchanged. As a **separate** check for larger bodies, use a
two-sided history, not just the last frame near the obstruction. See
[Deep SORT](https://arxiv.org/abs/1703.07402),
[Deep OC-SORT](https://arxiv.org/abs/2302.11813) and
[TrackletNet](https://arxiv.org/abs/1811.07258) for appearance over time
and motion. These inspire the test, not a claim to implement their networks.
Use actual observed samples, not learned descriptors or a path in the road
map. Limit to 6-16 missing samples, compatible forward motion, no competing
path in the intervening corridor, at most one skipped endpoint sample per
side, and three independent image matches from a gallery of up to seven
real observations on each side. Do not force a class match between a
three-wheeler and a car: preserve the inconsistent labels. Omit this pass
from the primary results if it changes protected movements, links a wrong
successor or appears to join different vehicles on inspection. Challenge
it with artificial gaps, all eligible size-matched rivals, the deleted
penultimate sample and raw crops. A longer link adds no missing centres.

The independent optical-flow estimate can also be tested when the detector
fails. Require two 30 Hz feature paths consistent within half the 12 px
guard, no competitor within 24 px and two-way matching against both endpoint
patches. Report any such centre as image motion only, never a detector hit.

The consecutive seven-image gallery found 7 matches on one large body and
none on the other: the latter sat beside the occluder while stationary.
Compare sampling by *distance*, skipping repeated views until the observed
centre moves another model metre. Keep at most seven views over eight seconds
per side (do not cross another ID or any hidden time). Keep the same number
of required matches and every other guard. Test the same motion-eligible
controls, including all wrong successors even when the corridor veto stops
them. Save the original count even when the spaced gallery also succeeds.

The distance check added **no** acceptances. The raw crops show the square
41 px patch includes substantial neighbouring white vehicles and a sign.
One further test: compare the central 25 px (same as rider trial) in that
same gallery with the same forward/reverse criteria. Require three distinct
votes here as well. In addition to the motion-selected rivals, substitute
the closest other large vehicle present at each plausible break, even a
stationary or opposite-going one, and run the same image-only comparison.
Keep compact evidence separate if it admits wrong bodies. Separately try
the 30 Hz two-ended check and both detector scales on **all** natural long
candidates and one control of comparable length per other clip. Never add
positions in a gap just because the two endpoint crops look similar.

### Non-rider misses outside the development clip

Four three-wheelers on the separate windows were missing even at the seed,
although all twelve marked positions have a real cached four- or three-wheel
body proposal (the highest class flips). Compare the existing
[three-observation method](../motion_rule.py) and
[isolated supplements](approach_routes.py) on the same frames. No labels
are used for generating candidates. Do not recycle any proposal under an
existing trajectory; report genuine support by time, not just at the seed.
Since the other clips identified this problem, they are diagnostic for this
step. Do not imply a held-out generalisation result. Keep new segments separate
from official IDs and movements.

### Stopped riders

After the longer links, a previously moving track in the junction stopped,
then returned under four other IDs within roughly one pixel. A second rider
crept forward beside another motorcycle. Velocity is not usable for these
stops. On the guarded rider table, allow a short restart within one model
metre, zero to eight missed samples. Require appearance support from two
different saved frames at both ends, with no skipped observation in either
two-frame pair. Compare every intermediate raw sample to the endpoints in
both directions. Require both matches, agreement within four pixels, and no
competing rider within half a model metre of that position. This tests
identity; a matched template is not a released detector position. Require
mutual exclusivity and a chain attached to actual movement (span >= 2 model
metres). Test separate continuous rider tracks by hiding up to eight samples
and by substituting nearby unmatching riders. Keep unsupported breaks open.

The appearance test alone accepted 19 substituted track numbers (some are
duplicate static boxes). Eighteen lack 32 px of movement even over their
whole available past, but one had travelled before spending many samples in
the same clutter. Testing only total displacement is not adequate. Keep
the failures. For the next comparison require a recent arrival: at least
32 px net approach in the last two seconds of the chain's first fragment,
with at most one missed sample in that recent interval, and no third rider
within one metre at either end. Retain later restarts only when anchored to
that arrival, not as a free-standing stationary cluster. Apply the arrival
test to the actually visible source prefix of each split. In the wrong
successor test hide the unused continuation at both ends, not just the gap.

### Repeated observations of one object

The all-road overview exposed extra labels attached to a long coach and to
short rider fragments. This is distinct from an exact same-box class clash.
Check simultaneous observations only, in all clips. Use intersection over
the smaller raw detection area ([SAHI's matching options](https://github.com/obss/sahi/blob/main/sahi/predict.py))
to expose sustained overlap, not to merge neighbours on a single frame.
Match raw boxes to same-size-family centres within 12 rectified pixels. Inspect
at least three shared samples per pair, including endpoints, with broad
motion and size guards. Report the raw positions alongside any exclusion.
Never fuse two positions by averaging. Protect movements and the left-line
cohort. A long coach can have offset boxes along its whole body; an ambiguous
centre should not create two queue members. Check nearby parallel riders
before adopting any time-local suppression.

### After freezing the reviewed branch

The four remaining premature ends are not equivalent. There is a track
behind a fixed obstruction, a car that stops very close to a coach, two
riders next to other vehicles and a further stopped rider at the replay
boundary. A flow can stay on a stationary **sign**, not on a stationary
vehicle. For that reason neither smoothness nor an increasing number of
links is a success measure.

* [Airborne multi-object association](https://www.mdpi.com/2072-4292/10/9/1347)
  distinguishes obstruction by the scene from overlap with a moving body.
  [Tracktor](https://arxiv.org/abs/1903.05625) and
  [ByteTrack](https://arxiv.org/abs/2110.06864) motivate looking for
  detection evidence on the two sides rather than propagating the last
  known state. These are principles for tests here, not new tracker imports.
* Revisit the **same** longer moving candidates, including artificial
  gaps and alternative successors. Do not relax the motion, corridor or
  exclusivity conditions. Require compact votes from three different
  samples per side, a wider patch match and an unambiguous win against a
  nearby *different* vehicle. Test the alternative as if it were the real
  match, with the true match as its competitor. Reject the rule on any
  wrong choice. Count an ID association separately from a position and
  leave the time under the obstruction unplotted.
* At a queue test the alternative of local, short-range visual tracking
  using forward and reverse image agreement through **every** step. Check
  continuously observed control tracks with artificial breaks, challenge
  them with real adjacent vehicles, and compare with the frozen result.
  Work from raw registered frames, not interpolated centres or the JPEG
  review copies. Weak detections should never start an ID. On any release
  retain the exact proposal coordinates and their provenance; do not
  publish a template position as a detection. Preserve every previous
  movement and check for new rival labels. Test results stay separate
  from reviewed/ so a new failure cannot change the audited baseline.

**Independent traffic check for the moving candidates.** In this mixed
traffic a lane name alone does not imply who follows whom (see
[leader/follower identification in non-lane-based traffic](https://arxiv.org/abs/2405.10665)).
Measure relative to the candidate's displacement, *not* the map axes.
On both sides of the gap require the same nearest leading and trailing
non-rider within one model metre laterally and 2 to 12 longitudinally.
Both must be observed on continuous pieces across the gap. Neither
endpoint nor the test substitute can act as a witness. This is a
conservative rejection test; do not reconstruct hidden positions from
the motion of the neighbours. Use the existing 0.06 match margin against
the paired alternative and veto if that alternative also has three
compact votes. Report positive support as well as wrong choices, including
the case where no control survives.

At the original central artificial gaps **none** of the 750 positive
controls had both traffic witnesses. The motion-plus-image check cannot
be validated on a control with no such traffic. Keep that result. Search
all start times of uninterrupted non-rider pieces, lengths 6, 9, 12, 15
and 16 missing observations across the six clips. Exclude the natural
candidate endpoint IDs. Select the first qualifying window per source
piece and gap length using geometry alone. Require the exact same traffic
test after hiding the paired alternative. Evaluate the frozen appearance
and relative-score tests in both directions; report distinct bodies and
clips separately as adjacent windows are not independent.

**Stationary control.** For all observed tracks that have already moved
at least two model metres, ask if a new track of the same size family
starts within one metre after 1 to 50 missed samples (up to 10 s). Also
test internal gaps and truncation in the last two seconds of the clip,
using an actual cached detection at the final frame in the latter case.
Require at least three observations at a new track. Use the existing
forward/backward corner test through every registered sample at replay
cadence, not the much longer moving-distance test. Both ends must have
four persistent inliers, centres must agree within six px throughout,
both endpoint patches must match, and the closest third track must be
more than eight px away and farther by at least four than the disagreement.
Require mutually exclusive starts/ends. Test gaps inside continuous tracks
of 1, 3, 6, 8, 15, 25 and 40 samples. Substitute the closest same-family
other ID too, even outside the one-metre search. Avoid exact duplicate
tests. A substituted acceptance disqualifies the rule.

Independently evaluate cached detections at every supported time. Allow
weaker saved boxes only when the **entire** gap is supported by actual
detections (including a proposed end-of-clip extension), with at least
three consecutive detector hits counting the real anchors. At least 0.15
confidence, within six pixels of both estimates, no conflicting proposals
and no other track within 12 pixels. Do not silently mix this sensitivity
check into the original 0.35-retile result.

**Departure check.** The stop gate passed 3 of 1,024 substituted track
numbers and is rejected in full. All three were short, overlapping
alternate labels with less than one metre of total displacement, and
their last visible observation *was* the proposed restart. The pixels
look like one body, but overlapping labels must not qualify as independent
departures. Keep these failures. For a second approach require actual
travel (at least two model metres from an endpoint) on the observable
side of *both* endpoints. Challenge with the nearest additional eligible
departing rival as well as the original substitutions. Do not use the
hidden portion for visible travel.

For a real restart compare the signed displacement of the matched
endpoint patch against forward minus backward displacement at **each**
sample. Require agreement within 2 px, absolute difference at most the
original 12 px uncertainty radius, four persistent corners each way,
third-track clearance >12 px and >4 px beyond the raw disagreement.
This tests a constant detector-centre offset, not just a larger tolerance.
Keep observations at their unaltered coordinates. Test real gaps with
the same two detector scales as before, using the unchanged 0.35 and
12/24 px checks, and compare with hidden positives and substituted
endpoints. Do not force full support at a stop.

An extension to the end of the clip has no distinct departing ID to
associate. Check **only** the existing ID's uninterrupted detector series:
at most 2 px uncorrected flow disagreement, clearance over 24 px,
appearance, real detections throughout. Keep it distinct from any
identity link. Retest every substitution including the three failures.

### One last detection check, after freezing traffic/

Remaining issue: an identity can be connected even with no observation
at a particular time. In the linked cohort 40 breaks now contain 108
unseen samples. Do not optimize the identity score by cutting tracks
short. **Count correction before scoring:** the programmatic sum over
all 46 histories is 110, including two missed samples on a side turn.
Use all 110. Check these times plus the one remaining early termination.
The [aerial benchmark](https://ris.utwente.nl/ws/portalfiles/portal/277367977/Object_Detection_in_Aerial_Images_A_Large_Scale_Benchmark_and_Challenges.pdf)
motivates checking orientation, and [test-time augmentation](https://arxiv.org/abs/1910.13302)
motivates comparing transformed inputs. The views are correlated, not
independent measurements. Use four lossless quarter turns of the same
640 px input crop, centred at the previous observation. Undo the transform
on detector coordinates. Do not average centres or retrain.

* For each real gap hide one continuous interval of the same duration and
  size family from another clip. Also substitute the nearest other endpoint
  in each case. Use 30 Hz registered source motion in both directions.
  Require the original 12 px agreement and at least four persistent
  inliers either way. Compare the unrotated input with a two-vote rule:
  two distinct orientations within six px of each other, both matching
  the two flow estimates, best score >= 0.35 and second >= 0.2. Any
  conflicting strong proposal, third track or simultaneous new candidate
  within the 24 px guard disqualifies the claim. Retain a real centre
  from the strongest supporting view. No new IDs or movement losses;
  no accepted substitutions. Reject rather than lower a threshold.
* For an early end with no later observation, screen all remaining times
  for repeatable detections proximal to the last point. It is a visibility
  audit only, never a position or an association. A single view under a
  coach, or a shot of a nearby person, cannot certify continuity. Review
  the original video before accepting any new positions.

**Post-test quality decision, not pre-registered.** Voting produced 13
new candidates versus 5 on the standard view, but the worst distance to
the withheld track worsened from 8.10 to 8.71 px. A car-class detection
on a truck was 8.37 px from forward flow and gave a near-stop on the next
sample. For additions from this trial only, use the earlier six-pixel
position guard on each direction rather than the broad 12 px guard. This
admits 12/110 real and 49/110 artificial positions, with worst held error
5.23 px. Report both, do not claim the stricter comparison is blind.
Only add verified positions that are absent in traffic/. No re-labelling.

### Do the longer queues hold up on the image?

The 347-sample map shows a 49.63 m **centre** span on its final frame,
larger than any in the old 150-sample crop. Do not turn a centre span
into a physical queue length. [FHWA field definitions](https://ops.fhwa.dot.gov/publications/fhwahop08054/sect3.htm)
distinguish a distance to a stop line from an observed line of traffic.
The [SUMO area detector](https://sumo.dlr.de/docs/Simulation/Output/Lanearea_Detectors_%28E2%29.html)
also distinguishes speed, time and spacing. There is no located stop line
in this layer. Keep the original group rules, plus separate tests:

1. Freeze the 247 group snapshots, their centre positions and membership.
   Replay the tracker on the same cached boxes, requiring exact raw centre
   agreement. Never assign the nearest box to a different track; do not
   infer box sizes for additions without tracker geometry.
2. On the extension beyond the original 30 s prefix, inspect **one peak
   per distinct lane and ordered membership**. Mark rear of last vehicle
   and front of first on lane-oriented original-image tiles before seeing
   the edge outputs. Flag ambiguous ends. Evaluate the frozen paired
   estimate from road_envelope against the box chord and edge alone on
   the same visible subset. This is a temporal check, not a different site.
3. Compare fitted low speeds to the previous forward/backward roof-feature
   check. Require the full trailing second on the same unbroken piece for
   every member, each at most 5 km/h. Report conflicts and missing evidence,
   not a changed group membership. Use only confirmed groups with paired
   ends on the observed lane arc for the secondary geographic span. Check
   the peak against the raw frames, including any vehicles beyond each end.
   Mark support near survey limits. No extrapolation or guessed bumpers.

**New trial after the centre check.** The centred feature window lacked a
full second on 16 snapshots. All involve the same long, white-roof vehicle.
Two other snapshots exceeded the threshold. Keep that result, including the
two conflicts. [Shi and Tomasi](https://cs.ucf.edu/courses/cap6411/cap6411/spring2006/shi_tomasi_94.pdf)
motivate looking outside a low-texture centre. Use the existing
[forward/backward](https://dspace.cvut.cz/entities/publication/4f34fd8a-dffe-4857-96c2-42ed3d5a8449)
test from junction_patch, on two separate 2 m square windows centred 85%
of the way to opposite chord ends. Measure from the current image back
to **every** sample of the preceding second; never compare across a lost
sample. Require both textures, 2 px agreement, the original mutual peak
and distinctiveness checks, and consistency within 12 px of the measured
centre displacement. Neither endpoint may exceed 5 km/h for the second.
No averaging a fast end into a slow decision. Check all qualifying painted
car-size observations against the original motion test including fast and
borderline controls. No replacement of a measured roof conflict or of
missing body edges. Keep this trial separate and show any disagreements.

**Texture selection after the fixed-window trial.** Fixed windows left
14/16 cases unsupported. In the final second the nominal rear patch is
on a white roof seam, and in some earlier samples it crosses onto a
second car. Of 2,693 checks with both signals, 24 threshold decisions
disagreed, all within 1 km/h of 5. Do not retry multiple patches until a
match happens. Select exactly one window in each half by the strength of
two-dimensional gradients **on the current image only**, inside the chord.
Require the two windows to be disjoint. Apply the same checks against all
five earlier images and compare for every control again. For an extra
motion-supported group require both ends at most 4 km/h (1 km/h guard)
when the central signal is absent; do not accept a conflicting measurement
or a result contradicted by the fixed windows. Withhold the extra layer
if a control faster than 5 by roof motion passes this guard. Keep this
separate from the original test. Inspection and controls share the clip;
the comparison does not certify physical accuracy or held-out behaviour.

**Different test: distributed corners.** A texture-ranked small tile still
missed the rear of the large vehicle. Both patch variants passed just
2/16 incomplete cases. Instead of adjusting patch placement or accepting
one end, test the whole footprint in two disjoint halves. Run the earlier
bidirectional optical tracker over one second of registered observations,
anchored on the current frame, with half-length from the box chord and
1 m lateral radius. Require four or more consistent corners per half
throughout all five increments, a strict majority of surviving features,
and the existing 2/12 px and 4 km/h guards. Only accept a new group if
the original check was incomplete, never conflicting; no test with known
roof speed >5 may qualify through this fallback. Where both methods report
motion, inspect disagreements. Stop after this test; preserve failures.
