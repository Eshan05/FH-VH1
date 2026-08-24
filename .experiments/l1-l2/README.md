# L1 and L2 experiment notebook

Reconstructed from the original development session, including shell-only probes.
[replay.py](replay.py) records the settings; [audit.py](audit.py) reads existing
results. See also [decisions](../../docs/memory.md), [L1](../../docs/l1_writeup.md)
and [L2](../../docs/l2_writeup.md). L3/L4 use the separate spatial-grounding studies.

## Running a comparison

From the project root in the project Python environment:

```powershell
rtk proxy python .experiments/l1-l2/replay.py
rtk proxy python .experiments/l1-l2/replay.py yolo-bytetrack-audit yolo-fasttrack-audit
rtk proxy python .experiments/l1-l2/replay.py intersection-masked-audit tight-audit --run roi-check
rtk proxy python .experiments/l1-l2/replay.py compare stabilized-sweep --geo .venv-geotrax/Scripts/geotrax.exe
```

No names lists jobs. Names alone show the ordered argument arrays. Only
`--run NEW_NAME` launches jobs. Select both sides in one invocation to share
inputs; e.g. compare runs L1 once, then projects identical detections twice.
A new directory under `artifacts/l1-l2/` contains plan.json, stdout.txt per
job and native outputs. Failed runs remain inspectable; names cannot be reused.
The list includes preparation, visualization and diagnostics, **not** that
many independent historical trials. Every tracking job has an optional
`-audit` suffix for continuity statistics. All paths below are project relative.

- Supply Intersection_Merged.MP4 and Multi_Road_Merged.MP4 in artifacts/originals
  or pass --videos DIR. Keep the embedded subtitle stream. FFmpeg is on PATH.
  Scene prefixes are intersection and multi; suffixes 0/120/240 extract frames
  (native resolution at 120 s, half width otherwise); srt extracts telemetry.
- YOLO uses local yolo26*.pt and the Ultralytics CLI. EDNet needs its local
  source and pretrained weights under .experiments/EDNet. RF-DETR requires
  its own package/checkpoint. Model loaders may download missing weights.
  Geo-trax 1.4.0 with SAHI and CUDA is a separate executable (--geo) and
  uses .experiments/GeoTrax/geotrax_hbb_yolov8s_1920_v1.pt.
- --osm expects the original Overpass elements JSON with nodes and ways,
  **not** the later baner.osm XML. --satellite expects a locally supplied
  reference image. Neither original private input is bundled.
- To add a variant, call track() with explicit changes or add() with one
  command. @self is the job directory, @job/file schedules a prerequisite,
  and :intersection etc. resolve external inputs. Paths are substituted after
  tokenization; no shell is evaluated.

## Original L1 trials

Historical observations below are **not** accuracy scores. Counts after
association differ from detector outputs. Timings are original single runs
on a GTX 1650, not comparable across cold starts. Unless noted, source
start is 120 s and every sixth frame was processed.

| Job or family | Historical evidence and decision |
| --- | --- |
| smoke-n, smoke-n-obb, smoke-s, smoke-m, smoke-l | Intersection JPEG, confidence .10. Nano OBB used 1024 and IoU .50, n/s used 1280 and .60. m/l restricted COCO IDs to 0,1,2,3,5,7. DOTA orientation did not solve local taxonomy. |
| hybrid-fp16, full-fp16, full-fp32 | YOLO26s + ByteTrack, 5 frames before masking. 113/60/60 IDs at 0.295/1.101/2.615 analysis FPS. The old --fp32 is now the default. |
| intersection-tiled, multi-tiled, intersection-roi, multi-roi | Same 5-frame control: 133/101 IDs without masks, 116/89 with them. |
| yolo-m, yolo-m-multi | YOLO26m control: 109 IDs in 5 Intersection frames, 101 on one Multi Road frame. |
| rfdetr | Small, 512 input on 1280 tiles: 615 detections, many overlapping false positives. |
| ed-medium-full-intersection | Full frame at .15: 199 detections, 3.284 s. Not a like-threshold comparison with tiles. |
| ed-{medium,big,large}-tiled-intersection | At .25: 133/152/142 detections in 2.917/3.663/4.333 s. B/L mistook a billboard for a bus. Medium retained. |
| ed-medium-tiled-multi | 257 raw detections at .25. |
| multi-masked, multi-zoom, multi-zoom-nms | One-frame 1280 ownership vs 640 ownership vs 640 global NMS, all resized to 1280: 203/160/188 IDs. The last audit had zero same-class overlaps. |
| intersection-unmasked, intersection-masked, tight, multi-unmasked | 179/116/103/257 IDs. Tight lost eight people near edges. Keep permissive mask. |
| lifecycle, intersection-mask, multi-mask | Single-frame ID summaries and ROI overlays. Intersection outline and filled overlay both retained 39 IDs; Multi Road 19. |
| canonical, frontier-60, frontier-30 | Five-frame class smoke and later compact-ID smoke both had 126 IDs. Both 10 s trail tests had 195 IDs, 4,502 observations and zero duplicate pairs. |
| intersection-30, multi-30 | 150 frames each: 351/693 IDs, 14,022/27,231 observations, 2/71 same-class overlap pairs. |
| ed-frame, geo-frame | Same .04 s window, stride 1: EDNet-M 1280 vs GeoTrax HBB 1920, 116 vs 88 IDs in first frame. |
| late | 330-360 s EDNet-M input to the later L3 study, not part of the 120 s comparison. |

### Association sweep

15 analyzed frames per job. The YOLO runs used **26s**, not the current 26m
default. EDNet-M used .15 detector / .35 high threshold instead of .08/.25.

| Job | IDs | Observations |
| --- | ---: | ---: |
| yolo-bytetrack | 123 | 1134 |
| yolo-fasttrack | 117 | 1125 |
| yolo-ocsort | 129 | 963 |
| yolo-tracktrack | 111 | 958 |
| yolo-botsort | 126 | 1137 |
| yolo-deepocsort | 129 | 963 |
| ed-fasttrack | 140 | 1346 |
| ed-bytetrack | 145 | 1367 |

EDNet FastTrack vs ByteTrack: 0 vs 3 overlapping pairs, 119 vs 143 internal
missing observations, 24 vs 26 singleton tracks. Fewer IDs alone would have
favored TrackTrack on YOLO despite losing coverage.

## Original L2 trials

- intersection-sizes / multi-sizes: class medians and p90 box dimensions,
  largest box per ID, top 15. Original Intersection excluded tricycles;
  current report shows them separately on both. crops-audit / colors-audit
  sampled up to 16 tracks x 2 (8 observations minimum), crops-full /
  colors-full up to 60 x 3 (20 minimum), 60 source frames between crops.
  Object coordinates were added to separate padded context from the ellipse.
  The first vote accepted 12% combined chromatic pixels and normalized by
  chromatic count. It was replaced by 25% for one hue over all pixels.
  Motorcycles and tricycles were then excluded; green became unknown when
  at least 12% of the surrounding pixels were green.
- intersection-baseline / multi-baseline: 13,649/26,108 valid observations
  and 224/452 kinematic IDs. The later Intersection regression repeated the
  same command. ground probes (1920,1080) to (2560,1080) at frame 3596,
  time 119.987; this is a scale check, not a measured road width.
- geo-clip stream-copies five seconds. geo-native uses 30 frames without
  SAHI; geo-preview renders it. geo-sahi and geo-sahi-save disable stabilization
  on one frame, the latter allowing length-one tracks. SAHI reduced observed
  throughput from about 2.9 to 0.3 FPS. Keep homographies, not its detections.
  geo-transforms covers 3596-4495. geo-late and geo-late-stride cover
  9890-10789 with default stride and stride 6.
- stabilized / compare: check detection fields, validity and IDs before
  pairing by ID. Original Intersection retained 57 tracks with >=100
  observations, 47 with zero median speed. Historical median absolute
  moving-track speed change 0.19 km/h; p95 absolute acceleration improved
  on 76 tracks and worsened on 32. Multi Road stayed telemetry-only.
- Append -sweep to intersection-baseline, multi-baseline or stabilized:
  minimum counts 1/15/25/50, strict median speeds above 0/1.5/3/5/8/10 km/h.
  Compare four-wheel classes, all motor vehicles, pedestrians and all classes.
  The archived “noperson” expression actually selected every class. The original
  Multi Road grid only used >=50 and two vehicle groups. Observation-level
  moving summaries are separate from per-ID medians.
- sift: SIFT 8000, contrast .02, ratio .68, MAGSAC 5 px. Original image
  pair had 1,048/8,000 features but only **one** ratio match: no homography.
  Grid labels are native 4K pixels. alignment-residential includes residential
  ways; alignment uses primary/tertiary only. Historical median road distance
  4.58 m, 84% within 15 m. Not surveyed calibration.
- demo-baseline and demo-stable cap labels at 24. demo-all raises the cap
  to 999; demo-multi renders 10 s without attributes. All use 1920 width, 5 FPS.

## Fidelity limits

These are current-code replays, not frozen historical binaries. Failed imports,
CPU/CUDA environment retries, presentation transcodes and repeated commands
are not separate methods. Early center-point ROI filtering preceded bottom-center
filtering and empty-tile skipping. The EDNet tracker pair predates canonical
classes. Compact public IDs, filled overlays and final color rules now apply
to all replays. These superseded implementations are described above, not
silently presented as selectable old code. The original FastTrack and ByteTrack
results should not be mixed with the later L3 SORT-family experiments.

For cached data without inference use `audit.py sizes TRACKS.csv`,
`audit.py sweep L2_DIR` or `audit.py compare BASELINE_DIR STABILIZED_DIR`.
The latter rejects changed boxes, IDs or valid flags rather than reporting
a change in the cohort as a change in speed.
