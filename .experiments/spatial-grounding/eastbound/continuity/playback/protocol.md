# L4 playback: test before replacing any view

Keep continuity/result/ (positions, crossing decisions, speed checks and films)
unchanged. This is a comparison, not new detector or map output.

- [Zhang and Wang](https://arxiv.org/abs/1611.06467) separate fragmentation
  from position instability. Here the display also drops *known positions*
  when a centre leaves a map mask. Count those independently of lost samples.
- [Heer and Robertson](https://sites.stat.columbia.edu/gelman/communication/HeerRobertson2007.pdf)
  argue for consistent visual identity and transitions respecting data
  semantics. [DynamoVis](https://link.springer.com/article/10.1186/s40462-021-00291-5)
  uses fading histories. Compare these ideas against the previous renderer
  before making any change to the underlying tracker.

## Checks

1. Check the native video cadence, exposure stability, and original 5 Hz
   camera registration against registration on every source image. Keep
   all original transforms at analysis times. No frame generation, frame
   blending, different exposure or detector rerun.
2. Separate runs interrupted solely by the survey mask from actual breaks
   in the source table. A secondary context marker must be a real position
   within a continuous piece, not an inferred assignment. It must not
   change a count, direction, lane or entry identity.
3. Test sampled display vs moving the marker along an existing edge, only
   when both ends belong to the same uninterrupted observed piece. Withhold
   each interior sample in turn on the six replays; compare against that
   observation. Inspect native frames between adjacent analysis times too.
   Preserve every measured centre exactly at its own time. Never join across
   a missing observation, even when an ID reappears.
4. Compare abrupt history clearing to expiry by age. Count the amount of
   visible history lost at track endings and inspect rapid changes on the
   map at equal output rates. Measure change in the actual encoded graphics,
   not just in software signals. Inspect before/after video under motion,
   standstill, occlusion and exit. History cannot act as a current position.
5. Do not publish unsupported measurements to quiet a status. Use the same
   group membership, endpoints and marker times. Inspect the last seconds:
   three of the five nine-vehicle samples have no supported outer span.
   Keep an exact-time diagnostic alongside any visual summary.

## Second comparison: the marker that jumps on the same roof

The first native-rate film still shows a dot switching between different
points on one long vehicle. Keep that film as the exact-position control.
For a *separate, labelled display only*, test a visual anchor. This is not
track repair. A class or spatial neighbour alone must never enable it.

1. Only consider pairs already checked on simultaneous images in
   ../reviewed/footprints.csv, with a displacement larger than a metre on
   the working plane. Require exactly one displayed input on each side of
   a label change, in the observed overlap interval. Protect the entry
   cohort and counted crossings. Do not change the data for any queue.
2. Take every fifth eligible switch in source order for a check on unmarked
   source crops. Before running the candidate, mark the visible body's two
   horizontal ends on both frames when readable. Compare the change in
   marker x with the change in their midpoint. Also compare absolute offset
   and inspect the worst switch. The marks are approximate inspection aids,
   not survey truth and not inputs to the display.
3. Use forward/backward point consistency as in
   [Kalal et al.](https://cmp.felk.cvut.cz/~matas/papers/kalal-2010-fb_track-icpr.pdf)
   via the existing feature-flow checks. Test a body-relative point only
   across consecutive, image-supported times. Compare to a marker on the
   raw observation. Reject unsupported transitions; never fill a missing
   time. Do not merge IDs or join trajectory lines across different pieces.
   Inspect reversals and unaffected traffic. A persistent anchor can be
   stable but on the wrong object: check both error and visual evidence.
   Reject if movement errors or absolute offsets get worse on the marked
   set, if a marker leaves its vehicle, or if any extra observations appear.
   Keep the data-faithful film regardless.

The centre patch failed its cycle test at four of 177 intervals, including
two changes near a fixed sign. One accepted adjacent interval had near-zero
displacement while the body moved. Compare coverage with five disjoint
patches along the projected footprint. Use a majority in *both* images,
reject opposing motion, and test on all intervals, including ones that
passed centrally. Mark the previously rejected steps and their neighbours
on a separate unlabelled sheet before looking at the distributed results.
For an uninterrupted, supported run, subtract the measured image motion.
Test one observed reference point minimizing total offset (medoid) and
one minimizing worst offset (minimax). No point is an average of detection
boxes. Keep the visualization separate from all calibrated measurements.

After comparing the two patch trials, also test excluding keypoints in
the existing approach-flow/persistent-colour.png mask at *either* end.
That mask was derived from other road survey frames, not by labelling
the sign in this test. Pad by the tracker window radius. Keep both the
forward/backward gate and the independent reverse-patch gate. Test all
intervals for regressions, in particular the wrong near-zero motion.
