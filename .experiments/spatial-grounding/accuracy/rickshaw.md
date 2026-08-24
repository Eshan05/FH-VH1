# Auto-rickshaw recovery

The previous shared tracker had usable detection proposals at all 13 of its
missed rickshaw marks in the original study. The gap was mostly in forming
tracks, not finding more pixels to run through the detector. This change uses
the same detections and no new model. It is offline, for the registered
Intersection view at 4K and about 5 samples/s. [Run guide](../../../docs/level_methods.md).

## Results

One mark is one vehicle in one annotated frame, not a unique vehicle.
Labels are sparse, local to each crop and all from the same video. One-to-one
box matching uses IoU >= 0.50 without requiring a matching type. The first
two rows are development checks. The last two were marked from raw images
before collecting those windows. The first fresh window also informed the
subsequent ID repair. None is an independent second camera.

| Mark set | All marks | Previous rickshaw matches | New matches | Shown as rickshaw | Shown as car |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original](shared.md) | 154 | 10/23 | 23/23 | 17 | 6 |
| [Additional review](rickshaw_marks.json) | 146 | 33/59 | 57/59 | 57 | 0 |
| [Fresh, 9300](rickshaw_fresh.json) | 68 | 16/22 | 22/22 | 22 | 0 |
| [Mixed traffic, 4770](rickshaw_mixed.json) | 76 | 7/16 | 14/16 | 14 | 0 |
| Total | 444 | 66/120 | 116/120 | 110 | 6 |

The original and mixed crops include motorcycles. The two other reviews
mark enclosed traffic only and score those proposals only. The six car
fallbacks are the **same** borderline vehicle, ID 21 in window 322. Across
these crops none of 317 matched non-rickshaw marks displayed as rickshaws.
The old tracker label alone said tricycle on 11 of its 66 rickshaw matches;
the new track evidence alone says tricycle on 29 of 116. Display inference
is not detector accuracy. There are parked rickshaws outside the marks that
still show as cars, and the underlying detector also mistakes some objects
for vehicles. No claim of scene-wide precision.

| Association | Matched / 444 | Extra boxes | Same ID at every mark / 144 | Rickshaw same ID / 40 | Split local IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| fasttrack | 317 | 4 | 96 | 20 | 2 |
| linked (previous) | 377 | 5 | 118 | 20 | 1 |
| recover | 433 | 5 | 133 | 34 | 5 |
| anchored | 433 | 5 | 136 | 37 | 1 |
| sustained | 433 | 5 | 137 | 38 | 0 |
| reconciled (default) | 433 | 5 | 137 | 38 | 0 |

Only local identities marked more than once enter the same-ID columns.
A missing mark fails that check even without a split. No previously matched
mark was lost: 50 rickshaw and six other observations were gained. All five
extras were motorcycle outputs, unchanged from linked. On the original
154-mark TrackEval regression alone, linked vs reconciled: 140 vs 153
matches, IDF1 0.945946 vs 0.990291, HOTA 0.810256 vs 0.848143, two extra
boxes and no switches each. Do not extrapolate those scores to the other
crops, unlabelled frames, the full recording, or real-time operation.

### Checks beyond the marks

- All 51,909 linked observations are retained with their original source,
  coordinates, confidence and class. All 1,165 additions are actual source
  measurements. Across 12 windows (423 ticks), the exported 53,074 rows
  include 51,407 valid L2 speeds and produce 53 L3 events. Frame/ID keys,
  evidence columns, speed validity and L4 bindings were checked. In a
  single local replay, association took 2.22 s, presentation 0.35 s.
  This excludes acquisition, kinematics, analysis, rendering and scoring.
- The final reconciliation did **not** improve sparse scores over sustained.
  It fixes an off-mark reacquisition: in 9300 a white car's ID 59 reappeared
  on a rickshaw at 9402. ID 108 now continues. Reviewed the changes at
  7085 and in the separate queue window at 5430 too. A mixed truck/rickshaw
  history near the edge at 8926 still splits; it has consecutive ownership
  and is intentionally not stolen.
- Four missed rickshaw marks: 3387 has only a weak truck proposal (0.16);
  4800, 4860 and 7607 have no overlapping proposal above IoU 0.05.
  The latter three have no measured position to show. The comparison video
  includes these frames. Trails reset on missing measurements.
- Visual inspection found two recovered scooter-sized tracks (2116/68,
  late/330) initially shown as cars. The narrow display rule now identifies
  them as motorcycles, without reassigning boxes. In the marked mixed crop
  41/41 motorcycle observations were retained. This is not proof of general
  two-wheeler classification.
- Replayed the three [queue windows](shared.md#short-raw-windows) with
  current defaults. Both methods flagged 12/19 positives and none of the 23
  matched negatives. Three more negatives lacked a matching ID. The seven
  missed positives all had tracks. No queue parameter or rule changed.

## Why these controls

[ByteTrack](https://arxiv.org/abs/2110.06864) and
[Seq-NMS](https://arxiv.org/abs/1602.08465) motivated checking low scores
against temporal evidence. [OC-SORT](https://arxiv.org/abs/2203.14360)
motivated inspecting reacquisitions against actual observations. This is
the project's own offline linker, not an implementation of those methods.

The [association registry](../../../video_intelligence/tracking/tracking_methods.py)
starts with the same motorcycle paths as linked. Reject new duplicate
proposals; allow a whole existing ID, not an arbitrary part of it, to
anchor a path. Require five observations, at least two scores >= 0.35,
travel of a median box diagonal and max/min diagonal <= 1.5. Renew support
within ten ticks, keeping at most two ticks beyond the strong ends. A single
stale assignment can be repaired only inside a fully observed path with two
consecutive neighbours on either side and no close pair on its old ID.

Viewpoint matters for vehicle recognition (see
[BoxCars](https://arxiv.org/abs/1703.00686)). The [display policy](../../../video_intelligence/tracking/vehicle_labels.py)
uses the smaller singular value of the local image-to-road Jacobian times
the raw box diagonal. This is a size **proxy**, not a 3D reconstruction.
Exclude clipped boxes. With five clean samples and two strong detections,
an interquartile range within 2.8-3.8 plus motion or repeated detector
support indicates a rickshaw. A moving 1.6-2.5 band protects scooters.
An uncontested detector majority needs two votes and no size conflict.
Use car for ambiguous light-vehicle evidence. Never rewrite detector or
tracker classes. Bands are empirical, not universal physical dimensions.
No method looks at the review marks, clip numbers or crop locations.

## Repeat locally

Run from the repo root in the project Python 3.12 environment. The source
archive includes this study for inspection; it does not embed the private
recording, SRT, GPU engine, frozen proposals, original study tree or
TrackEval checkout. Use the original local study, including `accuracy/run`,
`expanded`, `vendor`, and `junction-flow/{return-check,time-check,outbound-check}`.
The [earlier check](shared.md) supplies the three `labelled` captures
and the 11760 `late-4k` capture under `artifacts/tracking-parity/integrated`.
Use a new destination. These commands reuse the two fresh GPU captures:

```powershell
$a = ".experiments/spatial-grounding/accuracy"
$d = "artifacts/tricycle-study"
$srt = "artifacts/l3/verified/intersection.srt"
$video = "artifacts/originals/Intersection_Merged.MP4"
rtk proxy python "$a/rickshaw_study.py" --fresh "$d/fresh-control/capture.npz" --mixed "$d/mixed-control/capture.npz" --telemetry $srt --output-dir "$d/replay"
rtk proxy python "$a/review_rickshaws.py" --study "$d/replay" --video $video --output "$d/review.mp4"
```

For another comparison use `--cache "$d/replay"` to reuse the six short
review captures. Pick `--methods linked reconciled` or another subset;
`--export-method` must be in that subset when supplying telemetry. Omit
telemetry for tracking-only scoring. `--vehicle-labels tracker` is the raw
display control. The current local result is `$d/confirmed/summary.json`;
inspect `observations.csv`, `*-tracking.csv`, `times.csv` and the per-clip
`run.json` files. Both the cached and rebuilt review paths produced identical
default exports. The six-view `$d/rickshaws.mp4` compares the previous
linked/tracker output with the exported default on identical source frames.
The renderer needs FFmpeg with libx264.

Only if re-collecting the two fresh windows, with the trusted local engine
and new output paths, use these instead of the existing control folders:

```powershell
rtk proxy python -m video_intelligence.pipeline --video $video --start-frame 9300 --samples 25 --telemetry $srt --tracking linked --vehicle-labels tracker --output-dir "$d/recollect-9300"
rtk proxy python -m video_intelligence.pipeline --video $video --start-frame 4770 --samples 25 --telemetry $srt --tracking linked --vehicle-labels tracker --output-dir "$d/recollect-4770"
```

For the queue regression, replay each previous `capture.npz` through the
current defaults, then score the three kinematics files:

```powershell
$base = "artifacts/tracking-parity/integrated"
$q = "$d/replay-queues"
foreach ($w in "review-5490","review-9672","queue-east") {
  rtk proxy python -m video_intelligence.pipeline --capture "$base/$w/capture.npz" --telemetry $srt --output-dir "$q/$w"
}
rtk proxy python -m scripts.visual_queue_check "$q/review-5490/kinematics.csv" --window "$q/review-9672/kinematics.csv" --window "$q/queue-east/kinematics.csv" --output-dir "$q/result"
```
