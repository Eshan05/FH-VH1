# Junction continuity | experiment plan

Question: of the **same 30** accepted entry/exit traversals in road-flow, how many have
stable observed lateral evidence on both ends? Which part of each traversed route is
actually seen? Don't change the source tracks, the count, the camera, or the prior
definition of a lane. Keep gaps and the unsupported exit as negative controls.

* Replay and diagnose the previous intervals first. A stable observation is at least
  0.60 s on one piece, same gate, side and evidence source, without a dropped sample.
  Report both nearest evidence anywhere on that arm and evidence within one second.
  Compare with the tempting shortcut of accepting even one primary observation.
* Main-arm addition: allow evidence of the side of the road from an observed
  corridor and the prior edge checks, including motion beside a painted rim.
  Require consistent motion and side, not just being on a known approach. Never
  change paint or infer that an edge rider is in a painted lane.
* Side-arm addition: learn the used width from moving vehicles at the opening in
  the six map windows only. Try a robust split of that width with the previous
  8% ambiguity guard and check its stability across windows. Compare with the
  opening visible on the pavement. Side refers to the *whole mouth*, not a lane
  on that carriageway. Do not give different rules to different turns or IDs.
  Leave the position unavailable when it depends on which reference is used.
* Record the actual path from first context to last, without extending a label
  through unmarked space. Test whether unrelated prototypes explain those paths:
  withhold one crossing at a time, compare straight and observed route shapes
  without passing the true gates to the matcher. Check with the ends masked too.
* Check raw intermediate images (between sample times) and quantify possible
  tracking discontinuities against image motion. Do not silently repair switches.
  Choose separate 110-120 s and 245-260 s clips, outside the six map windows and
  previous tests. Use fresh IDs for each and mark visual checks before scoring.
  Retain uncertain examples and false calls. Report same-camera limits.

Relevant methods, not claims that these experiments replicate them:
[intersection influence zones](https://conferences.computer.org/icde/2020/pdfs/ICDE2020-5acyuqhpJ6L9P042wmjY1p/290300b633/290300b633.pdf),
[spatially sampled movements](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w35/Wang_Robust_and_Fast_Vehicle_Turn-Counts_at_Intersections_via_an_Integrated_CVPRW_2020_paper.pdf),
[trajectory similarity](https://www.tandfonline.com/doi/full/10.1080/10095020.2020.1843374).

## Additional check chosen after the first two clips

Those two clips produced 15 qualifying paths but no completed exits into side A.
Freeze the visible-path matcher now: compare chord, observed medoid, individual
exemplars and an oriented medoid (tangent radius half the approach width). Accept
only cost under half a width and a gap over twice the 16-pixel inspection radius.
Use every qualifying path in 220-240 s as a **targeted stress check**, chosen
because the survey shows outward motion here. This interval falls within the
195-245 s survey: omit that window from the movement envelope used to identify
test crossings. Use no surface vote, side, or assigned lane to select these
routes. Do not pool these with the original time checks or call them blind.

## Novel movement test after the stress check

The two same-arm returns in the stress clip are not in the main gallery.
The frozen direction matcher must be reported first, with no seventh example.
Try the two observed returns as a provisional seventh route. Test it on all
original cases and two separate time spans chosen from the two-second survey:
0-29 s (blue vehicle) and 68-90 s (white vehicle), including *all* qualifying
movements in both, not just the two requested returns. These are targeted
checks, not an unbiased sample. Remove the corresponding survey period from
the movement envelope in each. Preserve the same costs and guards. A return
must independently reverse between opposite travel directions on the same
physical arm with clear motion past the median tip. Do not add to the 30,
claim permission to make the manoeuvre, or train the shape library on the cars.

## Follow-up control: one box, two class labels

The blue vehicle changed IDs at frame 618. The two source boxes there are
bit-identical in all four coordinates (car and van). Replay the original
cached detections in all five clips, verifying track output against the saved
baseline first. In a separate branch, for a set of identical boxes whose
classes are *all* car, van, bus or truck, keep only the highest-scoring row
before association. Preserve order, thresholds, other classes and the original
rider layer. No overlap threshold, no ID stitching, no changes to the 30.
Pair gate-to-gate paths across branches using source time and centre positions,
not track numbers or movement class. Inspect every new, lost or changed path.
Do not treat more output as evidence by itself. The blue vehicle is a diagnosis
case; it is not a blind check. Test the same gallery without adding any cars.

## Remaining four audit rows (not a new denominator)

* The earlier rider repair could attach IDs but never supplied missing positions.
  For each one- or two-sample hole, carry features independently from the two
  adjacent centres through every intermediate raw frame. At each omitted instant,
  require both to have a coherent majority of at least four points, agree within
  8 rectified pixels, and point to a unique new detector box of the same vehicle
  family within 8 px of both. Use the same EDNet engine on a native 1280 square
  and a 640 square enlarged 2x; do not average uncertain crops into a position.
  Require at least one score >=0.35, retain the actual highest-score centre,
  withhold conflicting results, nearby competing tracks and partial sequences.
  No interpolated centre qualifies. Test this on one and two deliberately hidden
  samples at the temporal middle of every counted passage. Swap the successor
  for the nearest other same-family track there as a negative control.
  [Slicing for small objects](https://arxiv.org/abs/2202.06934) and
  [low-score association](https://arxiv.org/abs/2110.06864) are background;
  this is a diagnostic, not a reproduction or a change to the tracker.
* Treat side B as a heading check only. One continuous crossing in the original
  clip lacks a second outward heading. Search all five extra clips along that
  original observed extent for sustained transverse movement. Score both travel
  directions separately. Verify against raw frames and whether the old turn
  class survives using only a new outward direction. Never assign a side or lane
  from these sparse observations, or feed them back into the gallery.

The numerical return test uses the end of the **mapped link**, not an estimate
of where the concrete curb ends. Rounding the median is a separate visual
check in the recordings. No physical tip-clearance distance is reported.

### Control failure and follow-up

One displaced successor passed the 8 px rule in the 60 masked tests (two
tracks less than 9 px apart). Preserve it. For an ambiguity-aware variant
require separation from every remaining track at the hidden frame by more
than **twice** the 8 px radius, so the two tolerance circles cannot overlap.
Separately report proposals below the track-start threshold when the original
low threshold passes at both scales. They are not strong detections. Run the
same single- and double-hide and switched-successor tests with fresh crops on
all 76 other original paths, without using the new deduplicated car. Use
these to check the revised veto; the 60 diagnostic tests are not a holdout.

## Side A transfer diagnostic

The four right turns have clear shapes but no paired lateral labels. Keep
the result frozen. Record the observed lateral interval instead of filling
the guard. For every other crossing touching A in the five extra clips,
inspect exactly the nearest four opening samples. Exclude the clip's entire
survey window (if any), including from the composite pavement image, and
repeat the same checks. Compare motion-only, texture-only and agreement
at that endpoint, including left turns as controls. This tests how often
the opening supports a side, not side accuracy and not two-ended coverage.
Do not use it to choose the guard.
