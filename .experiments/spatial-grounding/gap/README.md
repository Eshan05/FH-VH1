# Offline ID repair

Run gap_runs.py gap_frames, gap_runs.py gap_inputs, gap_runs.py gap_eval, gap_runs.py gap_stress, gap_runs.py gap_view,
gap_runs.py gap_video from .experiments/spatial-grounding with the pybench 3.12
interpreter. Requires the previous hold outputs, local merge caches and video.
FFmpeg refuses to replace existing videos. All outputs are experimental.

The join rule uses motion from the three endpoint observations on each side.
Only bridge one or two missing samples at stride six, moving in compatible
directions, both predictions within six 1920-wide review pixels. Reject
ambiguous candidates. No coordinates, confidence or timestamps are changed.
The two development cases lacked raw motorcycle detections around the
predicted point for at least one sample. A detection at relative frame 60
was present but insufficient for the original three-observation rule.

Five-second windows: hold Intersection and Multi_Road, then Fresh (the
adjacent 25 samples from Intersection, not a new camera). Fresh marks
were recorded before testing. Per-window audit.csv uses 0 for unmatched.
84/85 matched checkpoints unchanged; 19 to 21 of 21 riders retain one ID
across matched checkpoints, with no shared IDs there. Six joins inspected
in joins.jpg (two pre-gap frames, then gap and subsequent frames); not all
are in the manual marks. Monitor outside these selected targets separately.

Fresh stress.csv: remove one then two central observations from each of ten
tracks, split the ID and retest. 20/20 reconnect; negative controls for
ambiguity, opposing direction and excessive gap pass. This tests linking,
not detector recall or precision. The algorithm needs future observations.
No L4 or production inputs replaced.
