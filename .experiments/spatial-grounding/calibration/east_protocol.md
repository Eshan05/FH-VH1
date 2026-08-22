# Left approach to the junction | check before replay

Question: which measured eastbound trajectories did a crossing-only display hide?
Use the same upper carriageway (NW-E in the rectified view), not NW-W. Read all
rows including slow or unassigned observations, not only assigned paint. Count
IDs separately from uninterrupted pieces. On this link split even a single
absence from NW-E. Compare to the pieces that actually entered the previous
[junction view](../junction-flow/transitions.csv), and keep their separate
fragments distinct. The midpoint and ends refer to existing covered pavement
probes, not inferred vehicle entry points, a physical stop line or screen edges.

Separate diagnostic: starting at the original frame, run the existing
[junction transfer pipeline](junction_transfer.py) through the last available
sample in one tracker session. Do not change settings, join tracks across a
restart, reuse a label as proof of identity, or fit the map to these tracks.
Verify the overlap with the saved source frames and positions before claiming
the same ID. Keep the earlier 30 crossings and the five shorter checks frozen.
For eastbound main-road passage test the two previously measured outer sections
of NW-E and SE-E in order, with an observed contiguous path across both gates.
A line through the junction is not itself a full pass. No filling gaps. Inspect
entrance and exit images and side turns separately. Refer to the existing
[controls and research](junction_protocol.md) for the road and gate method.

The old replay ends at 10784. Its one uninterrupted run spanning the measured
NW-E approach is the blue car, track 169, starting at 9950 after a one-sample
gap before the first section. The location of this particular car was visually
checked first on raw rectified strips, prior to running the extended tracker.
Approximate centre x coordinates read on strips (scale .68, origin 1420):
10784:83, 10844:161, 10904:257, 10964:362, 11024:492, 11084:638,
11144:791, 11204:955. It has left the image by 11264. These are a diagnostic
for maintaining identity, not blind evaluation marks or a tracker input.
Check the other traffic too. Do not use colour or numeric IDs to link boxes.

## Follow-up after seeing the raw replay, before any secondary detection

Check the two outer sections on every motor track, independently of the
completed-gate filter. Require both centres of each crossing pair on the
measured pavement and at consecutive times. A repeated ID on both is a
candidate, not proof of an uninterrupted trip. Keep the separate pieces.
For any same-ID candidate with a short internal gap between its qualifying
gates, use the existing [held-out gap check](../junction-flow/README.md)
unchanged: test flow from both ends, rerun both detector scales on a crop
set from the earlier point, require its original 0.35 threshold, 8 px agreement
and 16 px isolation. Also test the nearest other same-family successor.
Do not count a positive secondary finding as a baseline update or use it
to change the frozen events. If a negative control passes, abstain.
