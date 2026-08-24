# FH-VH1 | Raw-video accuracy pilot

[Missed ambulance](crossing-gap.mp4) · [Detection and queue review](failure-review.mp4) · [Manual labels](blind.py)

This is a small single-reviewer pilot on Intersection_Merged.MP4. It measures output against independent image picks, not against earlier predictions. It does not establish site transfer, complete video recall or real-world speed accuracy.

## Separation

- Crops were selected for varied traffic, not randomly. Labels were drawn by the assistant on raw images, with raw-only overlays and repeat inspection. Inference ran in the background; no prediction table or model overlay for these samples was inspected before the labels were frozen. [blind.py](blind.py) SHA-256: E22E379BAF8D3DAC71FA7DF25DA60502B06A305B130937F05B30C71864F01DC6. The later count correction is separate. This is not a second human annotation.
- [Collection](collect.py): 205 instants, stride 6, clips starting at frames 3906, 5700, 8242 and 9660. Detector and tracker settings unchanged. New relative to the six network runs, same intersection and camera; old geometry uses the same site and some registration imagery. The 5700 clip overlaps an earlier lane transfer exercise; its three easy labelled boxes are excluded from primary detection and tracking. Do not interpret this as a new site or pristine model-training holdout.
- Primary [crops](reference.py): 11 labelled frames, four short sequences starting at 3906, 8452, 9660 and 9852. 94 box observations, 39 local identities. The sampling gaps are 0.4 or 1.0 seconds, only two or three labels per identity at most. Fixed box sizes per ID and centre-in-region boundaries make IoU sensitive to small position errors. L and R/B crops have different extents. The last crop is a second excerpt of the same 322 s clip. No claim of independent draws.

## Results

**Detection.** [Per-class counts](classes.csv) · [Matched and unmatched boxes](detections.csv). Raw EDNet TensorRT output at the configured 0.15 cutoff, motor classes only. One-to-one maximum-cardinality same-class assignment at box IoU >= 0.50, then maximum overlap. Precision = matches / predictions; recall = matches / reference observations. Not average precision.

|Class|Matched / predicted|Matched / labelled|Precision|Recall|
|---|---:|---:|---:|---:|
|Car|27/34|27/29|79.4%|93.1%|
|Motorcycle|49/54|49/50|90.7%|98.0%|
|Tricycle|2/2|2/8|100%|25.0%|
|Van|2/18|2/2|11.1%|100%|
|Truck|3/3|3/3|100%|100%|
|Bus|2/2|2/2|100%|100%|

Only one bus, one truck and one positive van identity. Some extras are competing classes for exactly the same box, not extra physical vehicles. [Diagnostic](diagnosis.csv): keeping only the strongest exact-box four-wheel class loses six car hits and one van hit. Do not promote that rule from this sample. The centre diagnostic is class-agnostic and is not detection precision.

**Tracking.** [FastTrack](tracking.csv) vs [L4 input](l4-tracking.csv), rows named new. Upstream [TrackEval](https://github.com/JonathonLuiten/TrackEval) 1.3.0, HOTA averaged over the standard overlap thresholds, Identity and CLEAR at 0.5, pooled by sequence. Class-agnostic motor tracking. FastTrack: HOTA 62.46, IDF1 75.95, one switch, 61 matched / 3 extra / 33 missed. With the existing motorcycle linker: 81.40, 96.22, zero observed switches, 89 / 2 / 5. It regressed on the 8452 excerpt. Source rider boxes were recovered only by exact original centre; non-rider boxes come from replay of FastTrack verified against saved track IDs and centres. Uses the input to spatial grounding before optional local gap repairs, not an evaluation of all prior continuity interventions. Sparse samples miss switches and say little about long occlusions.

**Lateral position.** [Raw picks and outcome](lateral.csv). Unique nearest assignment within 12 half-resolution pixels via global matching, then compare the appropriate output type. Painted lane: 34 agree, zero opposite, six abstentions and four missing tracks out of 44 (77.3% end-to-end agreement). Median 10/16, outer 24/28. Geometric road half: 23 agree, zero opposite, four abstentions and one missing out of 28 (82.1%). Selected clear cases; all answered picks agreeing does not establish perfect accuracy. A stream is a population pattern, not a visible painted lane. No independent stream labels.

**Movements.** [Blind comparison](turns.csv) · [Review](turn-review.csv) · [Paths](paths.csv). Frames 8242–8956, three selected movements of large vehicles, not motorcycles or tricycles. Blind counts agreed numerically at 2, 3 and 0. A replay showed the first total hid two different misses. The initial manual count missed a [second white car](audit238.jpg); the tracker kept ID 97 on the ambulance but lost samples at 8296 and 8350, splitting the crossing. Reviewed counts 3, 3 and 0 versus 2, 3 and 0. Signed errors -1, 0, 0; mean absolute count error 0.33. This correction is not blind. Other movements and small-vehicle turn counts remain unscored.

**Queues.** [Image picks](positives.jpg) · [Errors](queue-errors.csv). No candidate queues at seven selected negative instants (two on the earlier transfer window). No clear positive standstill in the new excerpts. The two late frames 11930 and 11960 were previously seen during development: retrospective, four lane snapshots from one event, including bikes, not an independent positive set. Marked the extent of the visually slow line, excluding approaching traffic. Compared the longest single mixed group in the same lane at that time, not a union over holes. Reprojected lengths use straight endpoint distances in original image pixels. Visible ends available in 2/4: short by 609 and 323 px, mean absolute error 466 px. No supported ends at 11960. Centre spans in 4/4 fall short by 515 px on average; they measure something different. Visual slow lines may include users excluded by the model's speed, history or survey guards. These are not metre errors.

**Speed.** No independent timed ground distances, radar or instrumented vehicle reference found. Physical speed error is unmeasured. [Image motion proxy](l4-motion.csv): for eight preselected paths require three IoU matches on the same ID. Six supported, mean absolute error 3.56 original pixels/s in endpoint displacement rate. This tests neither the calibrated speed estimator nor the physical scale. No conversion to km/h.

## Local rerun

From FH-VH1, use the existing pybench 3.12 environment and the existing local calibration, frozen inputs, EDNet engine and FFmpeg. A project-local TrackEval 1.3.0 is in vendor. Its optional BURST segmentation dependency is not needed. Under .experiments/spatial-grounding/accuracy:

1. reference.py renders the hand labels. collect.py and then collect.py --replay are for a fresh run directory only. The saved run already contains detector arrays, registration, FastTrack and rider replay.
2. score.py, reference_runs.py diagnose and spatial.py read that cache. Use the named CSV links above. The older trackertracking.csv and trackermotion.csv were superseded by the explicitly named exports.
3. reference_runs.py film and reference_runs.py crossing render the review videos; both refuse to overwrite an existing film. Held frames are for inspection only. Source identifiers, not replay duration, determine all measurements.

Next: independently label longer contiguous tracks across the two gates and positive queues from a different recording, with an external distance/time reference. Do not tune on these pilot labels and reuse them as a blind test.
