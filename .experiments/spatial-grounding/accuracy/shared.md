# Shared tracking check

This is the historical `--tracking linked --vehicle-labels tracker` control.
Pass both flags to reproduce it. See the [rickshaw follow-up](rickshaw.md)
for the current defaults and the additional raw-video checks.

One native capture feeds L2, L3 and L4. See [the run guide](../../../docs/level_methods.md).
The historical 720p replay and the unlinked FastTrack control are not extra
stages. No L1/L2 edits, queue retuning, full recording run or speed truth.

## Frozen detection replay

The [study runner](shared_tracking.py) starts a new FastTrack instance in
each clip (23, 120 and 38 samples). It checks every native ID, class and
centre against the real-image run. The linker uses the original boxes, not
labels, road coordinates or predicted motorcycle positions. It reproduces
the [triple association](../motion_rule.py) and [gap rule](../gap_join.py)
in native pixels. Test the final **exported** boxes, not an intermediate
input file. L4 frame/ID/class keys must agree with L2 and every speed must
be the L2 value when valid, otherwise blank. L3 events need valid L2 IDs.

| Same detector and clips | Matched / 154 | Extras | Switches | IDF1 | HOTA | Same ID at all marks / 45 |
|---|---:|---:|---:|---:|---:|---:|
| Tiled FastTrack | 94 | 3 | 1 | 74.10 | 63.99 | 22 |
| Shared, linked | 140 | 2 | 0 | 94.59 | 81.03 | 40 |

The [existing evaluator](score.py) uses TrackEval CLEAR, Identity and
[HOTA](https://arxiv.org/abs/2009.07736). The separate same-ID check uses
one-to-one IoU >= 0.50 at each mark, requiring a match every time. The 25
marked frames cover 50 local identities in six excerpts of the **same**
Intersection recording. Exclude the three marks in the calibration-overlap
excerpt starting at 5700. Sparse labels do not prove continuity between marks.

Matches by **reference** class are class-agnostic, not classification scores.
Motorcycles account for the entire net gain (21 to 67 of 68). Tricycles
remain 10 of 23. Cars are 56/56, vans 2/2, buses 2/2 and trucks 3/3.
One excerpt (8452) drops from ten to nine matches; the improvement is not
uniform. These are regression checks, not an unseen test.

The pilot could emit a confirmed rider and a differently voted native ID for
one detection. EDNet can also emit several class scores for an identical box.
The shared run removes 79 duplicate observations (16, 48, 15 per clip) while
keeping every unique source box represented in the pilot and every confirmed
rider. It checks raw proposal ownership before Kalman adjustments; it does
not merge vehicles based on overlap. The 23,728 retained observations include
23,083 valid speeds. No conversion of an invalid speed into a stop.

From repo root, with the private study's `run/`, `expanded/`, frozen labels,
vendor TrackEval and project Python environment:

```powershell
$srt = "artifacts/l3/verified/intersection.srt"
rtk proxy python .experiments/spatial-grounding/accuracy/shared_tracking.py --telemetry $srt --output-dir artifacts/score-shared
```

Inspect `parity.json`, `linked-tracking.csv`, `fasttrack-tracking.csv` and
the three per-clip exports. The source ZIP includes the study script for
inspection, not the private study inputs or its full dependency tree.

## Short raw windows

Use the [video command](../../../docs/level_methods.md) once for each row.
Frame numbers are zero-based. The last window's original tiled proposals
were replayed with fresh background registration and exact native FastTrack
parity. The table reports the **largest per-frame median** error on reserved
background features, not maximum point error or metric calibration accuracy.

| Folder | Start | Samples | Observations | Valid speeds | Error (native px) |
|---|---:|---:|---:|---:|---:|
| review-5490 | 5370 | 24 | 2,226 | 2,135 | 0.74 |
| review-9672 | 9552 | 24 | 3,060 | 2,911 | 0.19 |
| queue-east | 10800 | 36 | 4,635 | 4,494 | 0.35 |
| late-4k | 11760 | 36 | 4,982 | 4,803 | 0.39 |

Use one independent state per window. The first three include the existing
[queue marks](../../../configs/l4_visual_review.json) after four seconds of
history. Review-9672 overlaps the frozen tracking study; these aren't four
independent holdouts. The fourth window ends at the last frame of the video.

```powershell
$d = "artifacts/tracking-parity/integrated"
$video = "artifacts/originals/Intersection_Merged.MP4"
rtk proxy python -m scripts.visual_queue_check "$d/review-5490/kinematics.csv" --window "$d/review-9672/kinematics.csv" --window "$d/queue-east/kinematics.csv" --output-dir artifacts/score-queues
rtk proxy python .experiments/spatial-grounding/accuracy/review_shared.py --video $video --output artifacts/inspect.mp4 "$d/queue-east" "$d/late-4k"
```

Continuity flags 12/19 marked positives. All seven misses have a track ID.
There are no false flags among the 22 matched negatives; four more negative
marks lack a matching observation. The older registered stream with the same
four seconds of queue state flags 10/19. With 13 seconds it flags 12/19 and
misses the same seven as the new run. Historical tracker IDs had prior
context even when queue state was restarted. This checks selected membership
decisions, not arm correctness, recall across the whole recording or speed.
