# Baner Road | L4 lane and trajectory evidence

[13 s highlights](highlights.mp4) / [Four carriageways](carriageways.mp4) / [Crossing close-ups](trajectories.mp4) / [Two separate time windows](time-transfer.mp4) / [Extra observations](edge-replay.mp4)

**Use the painted split on NW inbound.** NW outbound supports two traffic streams, not physical lanes. On both SE carriageways the data support only a coarse position nearer the median or the outside. A centre crossing the paint is not proof the whole vehicle changed lanes.

This is an offline experiment for the [L4 brief](../../../docs/l4_quest.md). The fixed [91.72 m camera-plane model](../calibration/elevation.md) and [previous replay](../road-flow/README.md) are unchanged. The accepted approximately one-pixel image alignment is not a check on absolute metres, speed, or queue length. No production code, source video, dataset or earlier track table changed.

## Best separate check

I froze the geometry and decisions, then ran the local EDNet detector on **187-192 s and 317-322 s**. These two intervals are outside the map sampling windows and earlier checks. Each starts a fresh tracker; the site and camera are still the same. The earlier map and its original links are not independent of the main 330-360 s replay. This is a time transfer, not a new-site test.

[Raw scoring table](transfer/scores.csv) / [individual picks and matched IDs](transfer/checks.csv) / [labels](../calibration/approach_transfer.csv) / [tolerance check](transfer/sensitivity.csv)

| Same map, different input evidence | Paint agreement | Other side agreement | Total agreement | Withheld | No observation |
|---|---:|---:|---:|---:|---:|
| EDNet + original FastTrack | 49/76 | 18/87 | 67/163 | 16 | 80 |
| Replace motorcycle layer with rider tracks | 67/76 | 63/87 | 130/163 | 24 | 9 |
| Also accept separate moving pieces and outer-edge context | 67/76 | 69/87 | 136/163 | 22 | 5 |

- No opposite-side or wrong-link answers among the 163 clear picks. With supplemental evidence, the first clip had 37/41 agreements and the busier second had 99/122. Of the five missing picks four were small road users. The three unmarked arms contributed 26/35 NW-W, 11/16 SE-E and 32/36 SE-W.
- I marked apparent centres and sides on raw strips **before scoring**. This is a visual sample at three frames per clip, not independent annotator ground truth, an exhaustive census, unique vehicles, or an accuracy percentage for all traffic. The same vehicle can recur. Of 265 picks, the other 63 were ambiguous and 39 parked. The method still labelled 19 ambiguous picks and no parked picks. Do not count the ambiguous ones as correct.
- One-to-one nearest pairs within 16 rectified pixels, no ID, class or side filter for pairing. A withheld result has a nearby observation but no trusted answer. Tightening the distance to 12 and 8 px leaves 135 and 133 agreements respectively. The 16 px tolerance is for finding the same body on a 16 px/model-metre strip, **not** the camera alignment error.
- Unmarked labels in the time check come from projected cross-sections, not the old corridor hints. This checks side placement in visible regions, not correct heading or identity through the entire junction. People and bicycles retain their source records but are not vehicles in the check. Some fast or edge-of-frame bodies still disappear. [Light traffic](transfer/review-5676.jpg) / [busy traffic](transfer/review-9572.jpg).

## Main replay

[Positions](positions.csv) / [map](approaches.geojson) / [counts by frame](counts.csv) / [supplementary geometry](context.geojson) / [junction context](gate-context.csv)

Intersection frames 9890-10784 sampled every six frames, or about 5 Hz. Original observations: 17,505 across 354 IDs, 377 paths, 480 continuous pieces. An ID is not guaranteed to be a unique vehicle. Of 8,187 current main-corridor samples, 5,114 have a primary label. All 5,114 are represented in the WGS84 map, including 21 isolated points rather than invented connections. The remainder are unassigned, not empty road.

| Approach | Link | Main samples | Assigned centres | IDs with an assignment | Meaning |
|---|---|---:|---:|---:|---|
| NW inbound | NW-E | 4,705 | 2,728 | 74 | Paint: 1,175 median, 1,553 outer |
| NW outbound | NW-W | 2,134 | 1,527 | 42 | Stream: 513 median, 1,014 outer |
| SE outbound | SE-E | 527 | 264 | 13 | Side only |
| SE inbound | SE-W | 821 | 595 | 22 | Side only |

- Join main results to [the earlier positions](../road-flow/positions.csv) by source_frame and track_id. Old lane, speed and slow-group fields are unchanged. Use measured_lane for painted assignments, including extension; stream only for supported unmarked flow; side for unmarked geometric evidence. The common where field must be read with basis. Missing means no answer. Use link_basis and original_state for [recovered road membership](link-review.csv).
- map_part and section_m identify a local section and longitudinal distance, not a continuous station through the junction. delta is signed position relative to the split in units of carriageway width, positive towards the outside. For 69 inherited lane assignments near oblique end caps, not all lateral lines are defined at that x. Keep the polygon label but withhold crossing analysis there.
- [Original movement counts](../road-flow/movements.csv) remain 17 through, 9 left and 4 right across six supported routes. The map also retains one uncounted, single-observation desire line. Of the 30 counted crossings, 11 have stable context on both arms, 8 inbound only, 6 outbound only, 5 neither. Read in_age_s and out_age_s: the closest stable side can be up to 5.81 s from the gate. Do not label that as a lane at the gate.
- [OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright) provide the underlying map reference. The new layer uses longitude, latitude and includes the calibration metadata. For the previous slow-vehicle estimates use the original [road-flow layer](../road-flow/network.geojson), not a union of experimental layers.

## What moved across the line?

[Event windows](changes.csv) / [sensitivity](change-sensitivity.csv) / [optical checks](verify-flows.csv) / [hand-marked source frames](verify-marks.csv) / [visible body bounds](silhouettes.csv)

- Require two opposite stable bouts of at least 0.60 s (four observations each), at most four seconds between stable endpoints, at least one model metre of forward progress between them and one observed sign reversal. No crossing a missing frame, piece, map boundary, or invalid interior. The bracket is a pair of observed frames, not an interpolated event time. The close-up pans using interpolated crop centres only, with dots at actual observation times. The three rows on each page have different source times, aligned around the respective crossing.
- **3 painted centre crossings:** [white vehicle 88](body-88.jpg), [rider 10165](body-10165.jpg), [blue car 169](body-169.jpg). The first two have visible examples clear of the stripe on each side; the blue car overlaps it in all six inspected endpoint images. These are apparent silhouettes, not ground-contact or intent measurements. **6 inferred stream shifts** on NW-W, not six legal lane changes. No supported shift on SE does not imply none occurred.
- With one second of dwell, 2 painted and 5 stream shifts remain. Requiring centres an additional 0.10 carriageway widths away from the split for a stable label at the normal dwell leaves 1 and 4. These counts are sensitive to event definitions.
- For each of the nine candidates, three raw mid-interval images (not samples from the tracker) were marked [here](../calibration/approach_transitions.csv). All nine have the expected endpoint signs; the middle mark is within 2.91 rectified px of the split. [Sheet 1](verify-0.jpg) / [2](verify-1.jpg) / [3](verify-2.jpg). This checks selected candidates, not missed shifts. Forward/backward optical flow supported 151/156 steps. A separate image patch check raised that to 154/156, with two steps still unsupported near a lamp pole for ID 10023. All eight complete combined sequences end on the expected side. Flow is reseeded at observed centres every six raw frames: a consistency check, not independent ID tracking.

## Geometry and alternatives

[Road surface](surface.png) / [edge probes](surface-probes.jpg) / [paint support](paint.csv) / [lateral modes](modes.csv) / [stability tests](mode-checks.csv)

1. Register 140 snapshots at two-second intervals in six windows [5,55), [60,110), [135,185), [195,245), [260,310), [365,395). Features outside major links align them to the same frame, with no optics refit. The [alignment log](alignment.csv) includes 50 earlier pulse frames, minimum 1,884 inliers and median 0.313 px residual. The two later test windows used [50 separate alignments](transfer/alignment.csv) with at least 2,000 inliers. The six temporal medians have equal weight in the pavement composite.
2. Trace the edge using sustained texture changes and a constrained path relative to the existing link. Mask persistent parked boxes seen in at least a third of samples and three windows. Require agreement in at least four windows within 6% of the width, interpolate only short bracketed gaps, never past the last reliable probe. Test both masked and unmasked edges.
3. Search for elongated high-contrast road marks repeated in a majority of windows. Six aligned candidates cover 72% of the NW-E profile. The other NW arm has three over just 9%; SE has none. For [additional paint by the junction](stripe-windows-2.jpg), require evidence of both the split and rim beyond the old polygon and retain the 10% lane-width margin, including end caps, plus a persistent-colour obstruction veto. The new [section](cap.csv) spans about 7.9 model metres and adds 319 positions across 29 IDs. The opposite end did not pass. Of 33 clear [end picks](cap-review.csv), 22 agree, 6 are withheld and 5 unmatched. Nine unclear and four beyond-section picks are separate.
4. Fit lateral density peaks on larger, road-aligned bodies, excluding close temporal repeats. The 7,736 [GeoTrax detections](occupancy.csv) are neither unique vehicles nor unique paths. The two strongest peaks need separation, a valley below 80% of the weaker peak, balanced support, and stability to time and spatial halves, edge masking and bandwidth. NW-E passes as a positive control; in [control-stripe.csv](control-stripe.csv) the median discrepancy from the prior split is 1.56 rectified pixels versus 4.93 for equal halves. NW-W has peaks at 0.31 and 0.71 of width; removing each window in turn gives a split between 0.505 and 0.525. [Longer held tracks](held-tracks.csv) support both sides. SE valleys are 87% and 89%, too shallow for that claim. Do not infer the number of legal lanes.
5. For unmarked assignments withhold the outer 5%, ends, and the 8% guard on each side of the split. Require agreement with the geometric half and alternate edge. For formerly outside observations only, require both edges, at least 0.6 s of consecutive forward movement, at least half a road width of progress and less than one-third that in lateral drift. This recovers 64 observations on four SE-W rider pieces, 63 with side assignments. It was motivated by development misses, not blind validation.

## Why the extra layer is separate

- [First comparison](method-audit.csv): on 97 clear main picks the prior hints agreed 71 times, geometric halves 83, pure density 80 with one opposite answer, and conservative agreement 82. On [new frames](hold-audit.csv) the conservative map went backwards, 35/52 vs 38 for the old hints. Most lost picks were close to the outer edge. Do not report only the more favourable first result.
- For the 120-130 s clip, the cached rider replay raised agreement from 11/56 to 44/56. Four remaining misses had detector boxes. An alternative all-body replacement recovered those but lost other observations. It tied the rider version at 50/69 on fresh picks. Instead, test [short supplemental pieces](supplement.csv) isolated from every existing centre and each other by over twice the pairing radius. Require directional continuity again after excluding overlaps. Two of the original four misses were on the same new piece. These IDs are not joined to old IDs. [Outer-edge evidence](fringe.csv) requires sustained outward-side travel along the link, with the centre no more than the existing 5% guard past either estimated edge. These 181 positions are not additional physical lane or stream assignments.
- [Joint audit](context-check.csv) / [pick details](context-inspection.csv). Across another seven frames the main and earlier primary layers agreed on 84/115 clear checks, rising to 90 with context (22 withheld and 3 missing). The frames were different but 79/81 matched IDs had already appeared on clear checks. That is why the two disjoint five-second checks above are the stronger evidence. None of these results measures full-video tracking recall.

## Running locally

Use the existing artifacts/pybench/env-3.12/Scripts/python.exe from [calibration](../calibration). Scripts and artifacts are project-local and Git-ignored. This is not a clean-checkout or release verification. Keep the earlier road-flow inputs, [map fitting evidence](../calibration/elevation.md), Intersection MP4 and transforms, L3 pulse120, class-flow and margin-flow, cached Intersection120 inputs in .experiments/tracking/merge, models, local tracker environment and all approach_*.csv visual marks. No live service is needed.

1. approach_views.py; approach_runs.py approach_occupancy only if occupancy.csv is absent (local GeoTrax 1920 weights at 1280 tiles); approach_routes.py approach_edges; approach_rules.py approach_modes; approach_rules.py approach_extension.
2. approach_pulse.py is cache-only; approach_rules.py approach_assign; approach_rules.py approach_audit; approach_routes.py approach_paths; approach_routes.py approach_verify; approach_runs.py approach_evidence. Use approach_rules.py approach_hold and approach_routes.py approach_context with --panels for unlabelled strips, then without it for scoring.
3. approach_transfer.py --collect is a one-time local GPU run with the TensorRT engine and settings recorded in artifacts/pybench/trtIntersection120/summary.json, stride six, ownership merge, 1280 tiles. It refuses a completed alignment file. The plain command uses only saved observations and marks. It does not launch inference.
4. approach_routes.py approach_video, approach_runs.py approach_close, approach_routes.py approach_context_video and approach_runs.py approach_transfer_video accept --preview for review images. Without it they render H.264 with FFmpeg and refuse existing movies. The inline highlights join the first 120 frames of trajectories.mp4 with the last 25 of time-transfer.mp4, repeating frames only for display. Run this from the output directory if the excerpt is absent:

```powershell
rtk proxy ffmpeg -v error -n -i trajectories.mp4 -i time-transfer.mp4 -filter_complex "[0:v]trim=end_frame=120,setpts=PTS-STARTPTS,scale=832:486:flags=lanczos,setsar=1,pad=832:520:0:17:0x111619[a];[1:v]trim=start_frame=25,setpts=PTS-STARTPTS,scale=832:520:flags=lanczos,setsar=1,fps=15000/1001[b];[a][b]concat=n=2:v=1:a=0,fps=15000/1001[out]" -map "[out]" -an -c:v libx264 -threads 3 -preset slow -b:v 200k -maxrate 228k -bufsize 250k -movflags +faststart highlights.mp4
```

5. In calibration, check_traffic.py check_approach verifies the exported layers and movies, including the excerpt; check_traffic.py check_road_flow checks the original analysis. Both suites passed locally (13 checks each).

Method background, not copied thresholds or a replication: [aerial lane marking geometry](https://isprs-annals.copernicus.org/articles/IV-1/147/2018/index.html), [trajectory-based lane division](https://journals.sagepub.com/doi/10.1177/03611981231182987), [lane maps and lane-changing behaviour](https://onlinelibrary.wiley.com/doi/10.1155/2022/6040122), [mixed traffic in India](https://mtreiber.de/publications/2024_05_26_HSFM_Paper.pdf#page=8), [forward/backward tracking](https://github.com/opencv/opencv/blob/5.x/samples/python/lk_track.py).
