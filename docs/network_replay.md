# Intersection Pulse: unified network replay

The review input is a completed [shared pipeline run](level_methods.md), not
the output of a second tracker. One box and one source frame identify the
same observation in the north-up map, camera, crop and readings. Neither the
L1/L2 implementation nor the L3/L4 analysis runs inside the viewer.

## Build

From the project root use the project Python environment (3.12), OpenCV,
NumPy, pandas and FFmpeg with libx264 on PATH. No detector or GPU is needed
to render a saved run. The packaged source includes the compiled JavaScript.
Use an unused destination. On the project machine the existing continuous
run and local interpreter work with:

~~~powershell
$root = "artifacts/intersection-full"
$py = "artifacts/pybench/env-3.12/Scripts/python.exe"
rtk proxy $py -m video_intelligence.l4_dashboard "$root/analysis" --video artifacts/originals/Intersection_Merged.MP4 --output-dir "$root/review"
~~~

Open **review/index.html** in an H.264-capable desktop browser. Keep the folder
together. There is no server, remote tile service, CDN or account requirement.
Do not open the source template in dashboard/l4 or the internal replay.mp4
on its own. Footage, crops, exact positions and identifiers are private. None
of these generated outputs belong in the source archive.

For another completed run, pass the directory containing run.json, the
untrimmed recording and the same profile used for analysis. The default
Intersection profile also checks the original video against its known
SHA-256. For the equivalent view without native colour crops, use the saved
full-run clean JPEGs and their index instead:

~~~powershell
rtk proxy $py -m video_intelligence.l4_dashboard "$root/analysis" --frames "$root/dashboard/assets/frames" --frame-hashes "$root/screens/source-frames.json" --output-dir "$root/cached-review"
~~~

The cache must cover **every** sampled source frame at the expected size.
A reference still, an annotated replay, or sparse selected crops will not do.
The viewer writes a manifest of source identity, counts and output hashes.
The two builds use different image sources, not byte-identical encodes.

## Review

- **Inspect** starts paused at a measured example, favouring a mapped movement
  with queue evidence. Restart goes to the first sample. The time is the source
  timestamp, including for windows starting mid-recording. Media frames
  contain the aerial view and source view side by side in time, stacked
  vertically in one stream. One decoded sample updates both views. A 30/1.001
  fps recording sampled every six frames plays at 5000/1001 fps. No invented
  positions on the intervening frames.
- Select a coloured head on the map, a box in the camera or a row under
  **Movements**. Only qualifying L3 pieces are inspectable. Selecting a row
  pauses at **completion**, which need not be the last observation. The white
  line follows the selected piece, with its remaining recorded portion dashed.
  The speed profile scrubs actual observations; amber intervals are queue
  membership. Outside the piece the crop and instantaneous readings clear.
  Other detections are optional unlabelled context, not selectable journeys.
- The heading is the direction of the L2 velocity clockwise from north,
  not body orientation. A stopped observation has no bearing. Speed and
  signed acceleration are estimates from L2's registered bottom points.
  The map displays L4's registered **box centres**. The maximum reprojection
  residual in the manifest checks agreement with the rounded image boxes in
  native pixels, not real-world accuracy. A size proxy is a depth-adjusted
  box diagonal, not body length.
- Detection evidence separates the detector label and score, tracker label,
  and per-sample display policy. The title is the movement-level display class.
  A car may be an ambiguous light vehicle. With the original video, the
  existing L2 crop selector and colour classifier vote on up to three native
  crops of eligible cars, vans, trucks and buses in the piece. Select a crop
  to see the matching sample. Mixed votes are disclosed. These are coarse
  appearance estimates, not verified paint colours. Unsupported classes or
  insufficient samples get no colour vote.
- **Traffic / Flow** distinguishes all qualifying camera-sector changes from
  journeys that also have a matching geographic entry, junction crossing and
  exit. The route bars are full-recording totals; Completed is cumulative at
  the playhead. A route filters the ledger and overlays the individual recorded
  paths for that group. Sector labels belong to the camera, not the compass.
  A sector-only movement can have projected points but no established link
  traversal. Pedestrian changes are not verified crosswalk events.
- **Roads** shows current assigned observations or full-recording distinct
  IDs per band, with median valid speeds for that same period. One ID can
  appear in multiple bands. Select a row to locate the section. Marked
  splits, stream estimates and road halves are not interchangeable with
  surveyed lanes. The north-up background uses the measured registration
  and stored ground projection. Geometry is estimated, with OpenStreetMap
  contributor data under ODbL.
- **Queues** separates the L3 slow threshold from L4's [membership
  decisions](movement_replay.md#queue-evidence). A span measures first
  to last observed centre along a carriageway, not bumper length.
  Amber map dots and camera boxes include all flagged members. Not all have
  a qualifying movement; only those that do can be inspected. No flag
  does not prove a clear approach. The header
  counts all active persistent tracks, not just coloured movement heads.
- The download menu contains the original L3 ledger and time series,
  L4 band metrics, map journeys and queue spans. The ledger retains tracker
  classes; display fallback does not rewrite it. L4 exports can also contain
  journeys not matching the exact start, end, observed samples and identity of
  any qualifying L3 piece. These are not silently joined by ID.

## Checks

After changing the TypeScript, compile all four classic scripts with
TypeScript 7 and rebuild the folder. For example:

~~~powershell
rtk proxy pnpm dlx typescript@7 -p dashboard/l4
rtk proxy $py -m unittest discover -s tests -p "test_level*.py"
rtk proxy node scripts/check_network_dashboard.mjs "$root/review" <playwright-core-directory> "$root/review-check" --all
rtk proxy node scripts/record_network_dashboard.mjs "$root/review" <playwright-core-directory> "$root/review-tour.mp4"
~~~

Use a locally available Playwright Core directory and Chrome. The browser
check exercises the generated file at desktop and phone sizes, including
actual playback, scrubbing, filters, selection and exports. The optional
--all additionally opens every movement through the ledger at its recorded
completion. The tour samples the real page sequentially at the source cadence,
with cuts between examples. It is not a live inference benchmark.

Append `--continuous` to the recording command for a single chronological
movie. It steps through **every** sample, following one qualifying road
user to the end of its observed piece before picking another. The selection
only affects the screen recording, never the per-frame counts or assignments.
The internal play button stays paused during frame-accurate capture.
