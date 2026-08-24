# Intersection L4 integrated replay

### Rebuild from cached observations

Start at the repository root with the original organizer-provided Intersection
video at `artifacts/originals/Intersection_Merged.MP4`. The source is required
even for map-only replay: the continuity schedule checks frame rate and length.
Use its original subtitle stream (not a transcoded clip). If missing, create
`artifacts/l3/verified/` and extract it with the first command below. Skip
extraction if already present. The tested benchmark environment used Python
3.12.13, NumPy 2.5.2, pandas 3.0.5, SciPy 1.18.1 and OpenCV 5.0.0.

```powershell
rtk proxy ffmpeg -v error -n -i artifacts/originals/Intersection_Merged.MP4 -map 0:s:0 artifacts/l3/verified/intersection.srt
$L4 = ".experiments/spatial-grounding/transfer-oblique"
rtk proxy python -B "$L4/junction_runs.py arrival"
rtk proxy python -B "$L4/l4_integrated.py"
```

The input is `junction_full.jsonl` (registered tracks), plus the repository's
geometry and calibration tables. These commands do not require inference or
Scratch. For video, also run `junction_runs.py junction_cache` to create registered frames,
then `l4_replay.py` with FFmpeg on PATH. Use a fresh output location for
exclusive video writes. Do not rerun `junction_runs.py junction_tracks` over the frozen
observations. The camera-specific tests and historical pilots are separate
from this replay; see the sibling notes for their additional local data.

Run from FH-VH1 with the benchmark Python environment: transfer-oblique/l4_integrated.py then l4_replay.py (video encoder uses exclusive output). See ../junction.md for the registered full-frame EDNet / FastTrack run and arrival.csv. One clock: native frame * 1.001 / 30. Cached observations, not a second inference run. Previous experiments preserved.

Map: registered 1280x720 centres scaled back to 4K, SRT-based local calibration at frame 9890, WGS84 GeoJSON. geometry.geojson contains approach outlines and estimated lane or stream axes. Arm names refer to camera corners, not north. Road fit uses OpenStreetMap contributors, ODbL https://www.openstreetmap.org/copyright . Positions are projected body centres, not surveyed contact points.

bindings.csv: 184667 observations incl people. No pedestrian traffic metrics. Direction compares recent displacement against inward road axis, not polygon name. 188 side observations conflict with spatial-only direction. Of 3561 non-person side observations, 846 lack direction evidence. Not a measured accuracy rate. No invented side lanes. Band metrics cover 29325 samples in ten estimated sections, including caps and flows; IDs may appear in multiple bands. Speed is one-second displacement, not instantaneous speed. Per-piece approach memory, no interpolation over lost samples. 165 observed crossing lines on continuous IDs, not exhaustive counts; selection uses completed trips, so the visualization is offline.

Queues: arrival plus Continuity. Estimated visible centre spans projected onto approach/central chord; split gaps over 12 estimated metres. No extrapolation to bumpers, unseen tails or beyond the junction. 610 spans across 440 samples. First 305.3 s; 437/447 sustained (~97.8%), only UR inbound, no additional event established. Lower-right brief hold unresolved. No independent validation of side queues or tail accuracy. Five screenshot cars and rickshaw present at 11964.

Checks: observation count, coordinate round trip, pedestrian exclusion, uninterrupted line lengths, member IDs, span lengths, all 1996 full and 232 excerpt video frames decoded. Full 5x; excerpts source cadence. Background paths show all journeys, bright lines show ongoing trips. Map is north up. Not a production deployment.
