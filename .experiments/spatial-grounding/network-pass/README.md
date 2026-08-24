# Radha Chowk | L4 road network replay

[Interactive replay](index.html) | [69-second film](network.mp4) | [Map layers](330/map/) | [Organizer brief](../../../docs/l4_quest.md) | [Experiment design](../calibration/network_protocol.md)

Open `index.html` locally. It contains the camera, geometry, controls and observations; no server or tiles are needed. The film is a separate 1920 x 1080 overview. Both use source frames 9890 to 11966 of `Intersection_Merged.MP4` (05:30.0 to 06:39.3). The 347 measured instants are six source frames apart. The camera plays at 30000/1001 fps.

- **Live tracks:** Network shows road matches and nearby context. All tracks exposes the other observations, including parked, peripheral and unresolved candidates. Search an ID or pick a dot. If a track has gaps, choose a continuous part; replay stops at that part's end. A hollow dot has no current link match. Switching layers does not change the on-network count.
- **Journeys:** choose an individual crossing, optionally by direction. White is the full observed piece, green the observed portion between the two gates. A gate is a fixed cross-section, not a guarantee of a longer approach. The nearest sustained lateral assignment includes its time from the gate.
- **Desire lines:** thin lines are the individual crossings. Each thick line is an actual crossing chosen to represent its origin and destination. Select a movement to see the contributing paths and inspect the representative. Side A to Side B has only one example, #10069.
- **Queues:** compare mixed traffic with the separate cars-and-larger control. End caps indicate visible vehicle ends; circles indicate centre span only. Try the longest visible group in each layer. The table uses median speed of measured members, not a zero for unmeasured speed.

## What changed

The [previous results](../eastbound/continuity/result/) and [previous playback](../eastbound/continuity/playback/) are unchanged. The same observed tracker coordinates and crossing intervals are retained. No track ID is joined across a hole by drawing a line. There are 586 tracker IDs and 1,000 uninterrupted parts, **not** a census of vehicles.

| Crossing set | Both road legs | Only one | Neither | Total |
| --- | ---: | ---: | ---: | ---: |
| Previous measured carriageways | 38 | 37 | 4 | 79 |
| Same crossings with side-road evidence | 52 | 25 | 2 | 79 |
| Including three more observed crossings | 54 | 26 | 2 | 82 |

A leg needs same-piece, direction-compatible road support on its side of the gate. Main-road support comes from the measured carriageway. A side road requires sustained motion in a registered corridor, not a surveyed lane. Gate-only, junction and broad map-prior labels do **not** count as road legs. The comparison measures coverage, not accuracy. All 38 formerly two-sided crossings remain so.

- The side roads use connected OpenStreetMap ways, the previous A opening and a B offset fitted from other time windows. [B calibration](branch-offsets.csv) is just three contributing passages; it never uses the main window. `south` and `north` are legacy camera keys for Side A and B, not bearings.
- In the main clip, 23 free ends gained [240 actual detector observations](330/extensions.csv). Of those, 231 were beyond the old region mask. A further two isolated, bracketed detections support #100 and #10021. This gives 38,822 positions versus 38,580 before. No interpolated position enters a metric.
- Of 2,171 previously uncertain motion samples inside the surveyed road, 505 now have an eastward sign and 213 a westward sign. Two of the former conflict with expected travel and remain unmatched. Another 1,152 have low motion, 32 are off axis and 269 are uncertain. Expected flow and measured motion are different columns.
- The 22,164 current matches comprise 14,326 main-road, 609 side-road, 3,868 connector, 2,698 moving map-prior and 663 gate-only samples. There are also 32 conflicts and 16,626 unassigned samples. Among the latter, 2,250 positions on 57 one-ended pieces (55 IDs) are retained as junction context. No far end, movement or queue is inferred for them. The all-tracks layer also exposes 595 parts completely outside the default display.
- Five other windows (`0`, `68`, `110`, `220`, `245`) have their own map outputs. Across all six windows, 76,103 original positions and 157 crossing intervals were preserved; the new tables have 76,525 positions and 161 crossings. The fourth addition is in `68`. These are different times at the **same** site, not six independent sites or the full recording. IDs are local to a window.

## What the layers mean

Use [330/map](330/map/) for the film. Coordinates are longitude, latitude in GeoJSON. East and north and distances are in the working model's metres. Join samples by window, `track_id`, `source_frame`. Use `piece` for continuity, not `control_piece` (historical key). Within a trace the clock advances by `stride` from `first`. A one-sample trace is a point.

| Files in each map folder | Meaning |
| --- | --- |
| [samples.csv.gz](330/map/samples.csv.gz) | Authoritative time series, including weak, conflicting and unknown results. `map_link`, `map_approach`, `map_flow`, `support`, `observed_motion`, `observed_flow`, `heading_deg`, speed, lateral and queue fields. |
| [network.geojson](330/map/network.geojson), [roads.csv](330/map/roads.csv) | Fitted carriageways, approximate side references, band polygons and axes; time series for main/side road evidence only. |
| [traces.geojson](330/map/traces.geojson), [assignments.geojson](330/map/assignments.geojson) | Every observed piece and 2,533 shorter runs split at link, support, direction, lateral or route changes. |
| [journeys.geojson](330/map/journeys.geojson), [crossings.geojson](330/map/crossings.geojson), [movements.csv](330/map/movements.csv) | Full pieces, exact crossing subpaths and endpoint evidence for the 82 movements. |
| [desire-lines.geojson](330/map/desire-lines.geojson) | Eight directed groups with member IDs and counts. At 41 equally spaced fractions of distance, choose the observed crossing closest on average to the pointwise median. Export its original coordinates, never the median or a resampled line. |
| [partial.geojson](330/map/partial.geojson), [partial.csv](330/map/partial.csv) | Extra one-ended observations, with the known leg only. The samples remain unassigned. |
| [bands.csv](330/map/bands.csv), [band-passes.csv](330/map/band-passes.csv), [lateral.csv](330/map/lateral.csv) | Ten measurement bands at all 347 times, midpoint traversals and sustained lateral transitions. Counts include empty times; a missing speed stays blank. |
| [screenlines.csv](330/map/screenlines.csv), [entry-checks.csv](330/map/entry-checks.csv) | Adjacent brackets versus gaps. Of 56 reviewed NW inbound entries, 46 are adjacent, three span a hole and seven first appear past the line. Only the adjacent 46 are strict entries. Entry checks are primary-only. |
| [queues.csv](330/map/queues.csv), [queues.geojson](330/map/queues.geojson) | Membership and centre arcs for every candidate group, with a separate visible arc when supported. Never sum both arcs. [Large-vehicle control](330/map/body-comparison.csv) is a separate primary-only comparison. |

**Lane evidence.** NW inbound (left side travelling right in the replay) has a painted split and a separate short end section: 6,962 supported positions. NW outbound has 2,609 two-stream estimates. SE inbound and outbound have 1,758 geometric half-road assignments. `lane`, `stream` and `road_side` are mutually exclusive. Three sustained stripe crossings plus one at the end stripe are distinct from seven stream transitions; two long ambiguities are not classified as changes. Side roads have no lane claims. See the [original survey](../approach-flow/README.md).

**Queue evidence.** Use a majority motor family per continuous piece instead of rejecting an entire ID on one bad classification. For example, #328 is no longer vetoed by a single tricycle label; it still does not qualify for a group. Require movement history, at least one second at or under 5 km/h, at least two longitudinal rows, gaps of 2.5 to 10 model m between rows and at least 3 m total centre span. Unknown or passing traffic in the envelope can split the line. Abreast riders alone are not a queue.

Guarded offline queues are the default. The primary export has 289 group snapshots (not distinct jams), 165 supported visible extents and five motion disputes. A confirmed dwell can be backdated only when preceding one-second travel also supports slow movement. Isolated unassigned motorcycles more than 1.25 m beside the line between slow neighbours need not split it. CSV estimated_m is geometry only, never a substitute for visible_m. This is one recording, not independent validation.

The previous map and viewer are preserved in 330/map-causal and index-causal.html. The rendered network.mp4 and historical browser/video checks below refer to that earlier export. For fresh builds run network_reports.py network_body before network_reports.py network_export (guarded-checks.csv); pass --legacy to both for the older queue rules and map-legacy output. This flag does not make the rest of the pipeline real-time.

**Operational queue-only replay:** run network_queues.py network_bounded --out <new.csv> (1 second budget), or add --lag 0 or --lag 2. The archived map-causal name is historical; it is NOT a zero-lookahead pipeline. See [bounded evaluation](../accuracy/queue-trial/lag.md).

## Checks and limits

- [Crop controls](330/tail-controls.csv): hiding the last three samples at eligible ends across the six windows recovered 223 observed centres on 79 ends, with maximum discrepancy 6.12 rectified px. This is a recovery control, not ground truth outside the old mask. [Review sheets](review/) include `tails-1.jpg` to `tails-7.jpg` (all 43 extended ends and four new movements), `partial-1.jpg` (seven longest one-ended pieces) and `groups-1.jpg` to `groups-3.jpg` (selected group examples).
- [Truncated crossings](330/map/censor-checks.csv): keep half a crossing by distance and remove the route label. In 141 of 164 directions the retained leg was reported consistently; 23 were withheld. This checks the known side, not prediction of an invisible exit.
- [Lateral checks](330/map/lateral-controls.csv): the selected `side` option on the previous 163 clear picks agreed on 136, withheld 22 and missed five. Not a new blind validation. [Direct end checks](330/map/direct-control.csv) overlap 155 earlier supported lengths; median absolute difference 0.018 m. [Visual endpoint comparison](330/map/endpoint-checks.csv): 39 of 42 marked endpoints available, median absolute difference 2.64 inspection pixels (24 px/model m). These share inputs and are not survey accuracy.
- Keep the [91.72 m camera fit](../calibration/elevation.md). A projected box centre is not tyre contact. Re-evaluating lateral labels at hypothetical 1 m and 2 m heights left 7,595 of 11,329 unchanged at both. Fifty-eight changed sides at 2 m on the short painted end. `stable_height` is a sensitivity check, not a correction. Model speed and length lack an independent ground survey.
- The film uses the previous vetted roof anchors for display only, with no transfer between IDs. The viewer uses observed centres. Heads move between consecutive samples for display; trails fade after a loss without inventing a head. The film's route overview rotates through **full-clip** counts, independent of the live counter.
- All 100 local checks passed. Both videos decoded to 2,077 frames. Comparing the encoded counter against the sample table at every video frame found no discrepancies. Offline browser checks exercised all 82 journey starts, 347 sampled times in both visibility modes, lookup, gaps, transport, queues, phone and desktop layouts (320 to 1512 px), and moving canvas pixels.

## Local verification and rebuild

This is an offline, project-local experiment, not a clean-checkout release or a real-time benchmark. From `.experiments/spatial-grounding/calibration` with the project's `artifacts/pybench/env-3.12` active:

```powershell
rtk proxy python -B -m unittest check_traffic check_elevation
```

The work depends on existing locally registered data: `artifacts/originals/Intersection_Merged.MP4`, `artifacts/l3/verified/intersection.srt`, the read-only L3 transforms, calibration and road survey files, `road-flow`, `approach-flow`, `junction-flow`, `eastbound/continuity` including the previous detector caches, playback matrices and `anchor-arc.csv`. The new crop step uses the local EDNet TensorRT engine and ROI from `artifacts/pybench/trtIntersection120/summary.json`. Preserve these inputs.

Build order in a fresh experiment copy with the prior evidence present, not over the saved results. Most outputs use exclusive creation; existing crop files can be reused. Run each Python script with `rtk proxy python -B`:

1. `network_evidence.py network_crops south`, `network_evidence.py network_crops north 330`, then `network_evidence.py network_flow south` and `network_evidence.py network_flow north`. Only the main clip had eligible B ends.
2. `network_evidence.py network_build`, `network_reports.py network_body`, `network_reports.py network_export`, `network_reports.py network_partial`. The final map tables supersede intermediate candidates in each window's `positions.csv.gz`.
3. `network_runs.py network_review`, `network_runs.py network_review --partial`, `network_runs.py network_queue_review`, `network_media.py network_movie`. Rendering uses FFmpeg, the local camera registration and Windows Segoe UI fonts.
4. Compile `network_view.ts` with TypeScript 7.0.2: `rtk proxy tsc --ignoreConfig --target es2022 --lib es2022,dom --module esnext --strict --skipLibCheck --noEmitOnError --outDir ../network-pass/view network_view.ts`. Use the actual TypeScript 7 executable if not on PATH. Run `network_media.py network_pack <path-to-lucide-static>` using the local Lucide package (0.577.0 here). The resulting viewer includes its icons, license and video.

Map fit: [OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright). The [protocol](../calibration/network_protocol.md) links the research behind the controls.
