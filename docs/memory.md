# Project Memory

## Context

- Solo entry for the FlytBase Visual Intelligence Hackathon on 22 Aug 2026.
- Machine: GTX 1650 (4 GB VRAM), 8 GB system RAM.
- Python 3.12 project managed with UV. Do not use npm; use pnpm if a TypeScript UI is later needed.
- Cloud upload is allowed. Gemini AI Studio and NVIDIA NIM endpoints are available.

## Objective

Build a traffic-analysis agent from unannotated 4K drone footage. Detection and tracking are the foundation; judged value comes from trajectory-derived insight and supporting evidence.

## Dataset

- `Intersection_Merged.MP4`: 6,495,679,393 bytes, 06:39.432.
- `Multi_Road_Merged.MP4`: 4,959,342,247 bytes, 05:04.971.
- Both are 3840x2160 H.264 at 29.97 FPS with per-frame `mov_text` telemetry.
- Telemetry includes timestamp, GPS, relative/absolute altitude, gimbal yaw/pitch/roll, focal length, zoom, and camera exposure metadata.
- Initial views use the same approximate drone position and altitude (18.566225, 73.771845; 70.47 m) but different gimbal orientations: intersection `-125.5/-63.1`, multi-road `-83.4/-18.5` yaw/pitch.
- Local source files are in `dataset/`; this directory is gitignored. OneDrive syncing is disabled on the machine.
- Use the private source recordings supplied separately; Google Drive is the fallback.

## Quest Progression

1. Detection & Tracking (100): classify road users and maintain stable identities.
2. Object-Level Insight (150): attributes/ANPR and real-world velocity/acceleration.
3. Aggregate Insight (200): counts, OD flows, speeds, queues, density, lane/modal metrics.
4. Spatial Grounding (100): use SRT telemetry to project trajectories onto real road geometry.
5. Network Reasoning (100): congestion origins, signal performance, conflicts/merges, desire lines, and obstructions.

Levels unlock sequentially. Each submission needs a code ZIP under 200 MB, a write-up link, and a video link.

## Working Strategy

Use one evolving pipeline:

`frames -> detections -> stable tracks -> grounded trajectories -> aggregate/network insights -> evidence clips`

- Unlock Level 1 quickly, add minimum viable Level 2 kinematics, then prioritize Level 3 (highest score).
- Use lightweight/tiled local detection and an established tracker; the hardware cannot support large per-frame VLM inference.
- Use cloud multimodal models only on selected frames/clips for interpretation, open-vocabulary reasoning, and reporting.
- Primary demo flow: natural-language question -> ranked timestamps/objects -> playable evidence plus computed metrics and explanation.

## Model Decision

- Current quality lead: EDNet-M VisDrone weights, 1280 px overlapping tiles, FP32, FastTrack. Keep YOLO26m as a generic-detector control rather than fusing both by default.
- EDNet-M is materially better at aerial road-user taxonomy: it detects many scooters that COCO YOLO labels as people and distinguishes vans. Canonicalize `pedestrian`/`people` to `person`, `motor` to `motorcycle`, and both tricycle labels to `tricycle` before tracking.
- EDNet-B/L run within 4 GB but were slower and produced a conspicuous billboard-as-bus false positive on the inspected frame. Medium is the cleaner current choice; do not select by VisDrone mAP alone.
- Use overlapping crops/tiles rather than shrinking the full 4K frame. The multi-road view should first be cropped to its narrow road corridor.
- Benchmark standard detection against a nano OBB checkpoint on the intersection view; OBB geometry is useful for aerial vehicle orientation, but its DOTA class vocabulary is too coarse to be the only classifier.
- Do not make SAM 3.1 the core pipeline. It is an 848M-parameter promptable segmentation/tracking model aimed at short prompted clips and data-center GPUs, which is a poor fit for a 4 GB GTX 1650 and dense five-to-seven-minute footage.
- SAM 3.1 remains optional for a short selected clip or difficult-object mask refinement if a remote GPU endpoint is available and the baseline is already complete.
- Do not implement SAM 3.1 Object Multiplex initially. Its published advantage accelerates dense SAM multi-object mask tracking on H100-class hardware; it does not remove the base model cost or produce the world-coordinate traffic data required by the higher levels. Revisit only as a short remote-GPU showcase after the trajectory pipeline works.
- Use NVIDIA LocateAnything as an optional remote open-vocabulary locator on selected full-resolution road tiles and representative track crops. It can refine classes such as van/LGV/HGV, auto-rickshaw, bus, motorcycle, pedestrian, and unusual obstructions.
- LocateAnything returns boxes/points for image-language queries but does not replace temporal identity tracking. Aggregate its crop classifications across a YOLO track instead of injecting sparse detections directly into the tracker.
- The NVIDIA credential authenticates against the standard hosted catalog, but that catalog does not currently advertise a LocateAnything model ID. Integration requires the exact endpoint/API snippet from the NVIDIA page; never store the credential in project memory or Git.
- Follow the pNEUMA-style system pattern: detection/tracking -> ground-plane projection -> trajectory smoothing/anomaly correction -> traffic metrics and map visualization. The trajectory data product matters more than pixel-perfect masks.
- YOLO is the lowest-risk engineering baseline, not an assumed accuracy winner. Validate standard and OBB nano checkpoints on the same short clips before committing the full-video run.

## L1 Prototype Evidence

- `video_intelligence/l1.py` supports full/tiled/hybrid inference, per-tile ownership regions, global class-aware NMS, road ROIs, canonical class voting, CSV trajectories, previews, and all installed Ultralytics trackers.
- ROI filtering now uses the bottom-center ground-contact point rather than box center, which rejects balcony/facade detections more reliably. Tiled inference skips ownership regions that do not intersect the scene mask, avoiding sky/building work on Multi Road.
- SAHI and a P2 small-object head (SOH) are complementary. The current tiler implements the useful SAHI core directly; SOH needs aerial-trained architecture/weights and is not an inference toggle.
- On one intersection frame, tiled EDNet-M at confidence 0.25 returned 133 ROI detections: 46 motor, 45 pedestrian, 22 car, 15 van, plus bus/bicycle/truck. Runtime was 2.9 s per frame after model load. Visual recall/classification was better than YOLO26m.
- Same 3 s/15-frame YOLO26s detector comparison: FastTrack 117 IDs/1125 observations; ByteTrack 123/1134; BoT-SORT 126/1137; OC-SORT and Deep OC-SORT 129/963; TrackTrack 111/958. FastTrack retained ByteTrack-like observations with fewer IDs and directly suppresses overlapping ghost-track initialization.
- Same 3 s/15-frame EDNet-M comparison before class canonicalization: FastTrack 140 IDs/1346 observations versus ByteTrack 145/1367. FastTrack again produced fewer fragments with almost identical coverage. Longer clips and manual event checks are still required because there is no ground truth.
- Online tracking alone will not guarantee stable identities for long gaps. Planned quality path: FastTrack online association followed by offline tracklet stitching using motion, geometry, class vote, and selective appearance evidence.
- Track-quality proxy on EDNet-M: FastTrack had 0 overlapping same-class pairs, 119 internal missing observations, and 24 one-frame tracks; ByteTrack had 3, 143, and 26 respectively. This supports FastTrack for duplicate/continuity handling but does not replace manual checks.
- On Multi Road, blanket 2x crop enlargement (`640 -> 1280`) returned 188 high-confidence objects after NMS versus 203 from native 1280 tiles, while taking about twice as long. Keep native tiles as the primary pass; use 2x only on the distant horizontal band if visual review shows worthwhile extra recall.
- Scene masks are intentional calibration, not per-frame segmentation. Create one road/sidewalk mask for each stable camera segment (SAM-assisted or manual), then reuse it. Preserve entry-to-exit traces and count completed movements only after offline identity stitching.
- Mask ablation at 120 s: intersection high-confidence proposals fell from 179 without ROI to 116 with ROI (35% removed, visually dominated by rooftop/balcony/signage false positives). Multi Road fell from 257 to 203 and runtime improved from 3.13 s to 2.63 s per frame (16%) because irrelevant tile cores were skipped.
- Do not replace EDNet with “SAM everything then classify.” Use EDNet for learned objectness/classes, the static scene mask for allowed ground surfaces, and optional crop-level reclassification for uncertain tracks. Motion segmentation is only a later missed-object audit because it loses stopped traffic and reacts to shadows/drone drift.
- A tighter experimental intersection mask reduced the retained high-confidence set from 116 to 103, including 8 people near road edges/sidewalks. Keep the more permissive validated mask as the submission default; `configs/l1_rois_tight.json` is comparison-only.
- Current reviewed preview: `artifacts/l1/frontier_intersection_final/tracked.mp4`, 10 source seconds/50 analyzed frames. It uses compact public IDs, 30-frame trails, and produced 195 unique IDs, 4502 observations, and no same-class overlap pairs in the continuity audit.
- Final L1 demos cover 30 continuous source seconds/150 analyzed frames each. Intersection: 351 IDs, 14,022 observations, 39.95 mean observations/ID, median length 12, 47 IDs present in at least 80% of frames, and 2 same-class overlap pairs. Multi Road: 693 IDs, 27,231 observations, 39.29 mean observations/ID, median length 14, 94 IDs present in at least 80% of frames, and 71 overlap pairs. These are continuity proxies, not ground-truth tracking accuracy.
- Final assets live under `artifacts/submission/l1/`; the code archive includes the project, UV lockfile, selected EDNet-M checkpoint, and EDNet license/source while excluding datasets, videos, and credentials.

## Researched Alternatives

- EDNet is the only requested aerial architecture currently backed by an official runnable repository and released VisDrone weights. WCD-YOLOv11 and YOLOv10-IAD are write-up comparisons unless reproducible official weights appear. “YOLO11 + CoordAtt” is a family of modifications, not one canonical checkpoint.
- RF-DETR Small ran locally but low-threshold tiled output produced too many overlapping false positives; it is not the current lead.
- FastTrack is the practical ByteTrack alternative for this scene. TrackTrack is strong on MOT17/MOT20/DanceTrack but lost too many observations in the local aerial test. Appearance-heavy ReID is unreliable on many 5-15 px targets; reserve it for offline stitching of sufficiently large crops.

## L2 Decision

- Keep EDNet-M + FastTrack as the source of boxes, classes, and IDs. Geo-trax 1.4.0 is selected only for its Stabilo frame homographies on the Intersection clip.
- The stabilized run preserves all 14,022 L1 observations, 224 kinematic IDs, classes, boxes, and validity flags. Long/stationary counts remain 57/47; median moving-track speed change is 0.00 km/h and median absolute change is 0.19 km/h.
- Stabilo lowers acceleration noise overall: 76 moving tracks improve versus 32 worsen, and median track p95 acceleration changes by -0.031 m/s^2.
- SAHI is not selected (about 2.9 to 0.3 FPS with questionable extra tiny boxes). SAM is not active because masks do not improve coarse class, colour, or kinematics here. Multi Road retains the earlier telemetry-only projection.
- Export local East/North plus per-object latitude/longitude. A manually checked Baner Road width of about 17.5 m is only an independent scale sanity check, not calibration ground truth.
- One OSM snapshot covers both views: Baner Road is two one-way primary ways with two lanes each; the cross road is tertiary with four lanes. Six signal nodes are present and no maxspeed is tagged. Intersection vehicle projections are a median 4.58 m from primary/tertiary centerlines (84.0% within 15 m), which supports alignment but not surveyed scale or speed accuracy.
