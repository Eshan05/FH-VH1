# L1: Road-User Detection and Stable Tracking from 4K Drone Video

## Submission Links

- Intersection demo: https://drive.google.com/file/d/1ftP_ubrDGPZtdPg4WFQUQ1zmlDbn4hDf/view?usp=drive_link
- Multi Road demo: https://drive.google.com/file/d/1zACksIlUGetzJQK7uKuUaCTpzDP2bqmw/view?usp=drive_link

## What I Built

This submission turns continuous 4K drone footage of Radha Chowk, Baner into a
structured stream of road-user detections and persistent identities. It handles
both the near top-down intersection view and the much harder oblique multi-road
view. Every analyzed object receives a stable ID, class, confidence, full-resolution
bounding box, ground-contact point, timestamp, and trajectory history.

Detected classes are person, bicycle, motorcycle, tricycle, car, van, truck,
and bus. The same trajectory data is designed to carry forward into speed,
origin-destination, queue, conflict, and road-network analysis in later levels.

## Pipeline

`4K frame -> scene mask -> overlapping tiles -> EDNet-M -> global NMS -> FastTrack -> class voting -> trajectories`

1. **Scene-calibrated masks** retain roads and relevant sidewalks while rejecting
   rooftops, balconies, construction areas, and unrelated background regions.
   Filtering uses each box's bottom-center ground point rather than its visual
   center.
2. **Resolution-preserving inference** analyzes overlapping 1280 px tiles instead
   of shrinking the complete 3840x2160 frame. Each overlap has a unique ownership
   region, followed by global class-aware NMS, preventing tile duplicates from
   becoming duplicate track IDs.
3. **Aerial detector:** EDNet-M is trained for the VisDrone road-user taxonomy.
   It was visibly stronger than generic COCO detectors on scooters, vans, and
   very small road users in the supplied footage.
4. **Canonical classes:** EDNet's `pedestrian` and `people` labels are combined as
   `person`; `motor` becomes `motorcycle`; both tricycle variants are combined.
   Confidence-weighted voting prevents visible per-frame class flicker.
5. **Occlusion-aware tracking:** FastTrack extends ByteTrack-style association
   with occlusion recovery and suppression of new IDs that overlap active tracks.
   Public IDs are compact and stable even though the tracker's internal candidate
   counter is sparse.
6. **Traceable output:** the pipeline exports an annotated MP4, frame-level CSV,
   per-ID lifecycle CSV, and machine-readable JSON summary in one streaming pass.

## Why This Design

### EDNet instead of generic YOLO alone

YOLO26m was a useful control, but its COCO vocabulary frequently classified
small scooters as people. EDNet-M's VisDrone training produced a substantially
better class mix on the actual footage. Larger EDNet checkpoints were tested,
but introduced a conspicuous billboard-as-bus false positive and added latency;
Medium gave the best observed quality/compute balance on the available GPU.

### Tiling instead of full-frame downscaling

Many road users occupy only a few pixels after a full 4K frame is resized for a
detector. Tiling preserves their source detail. A blanket additional 2x crop zoom
was also tested on the oblique view, but returned fewer retained objects and took
roughly twice as long. Native 1280 px tiles were therefore kept as the primary
configuration.

### Masked detection instead of segment-everything

Using SAM to propose every region would also produce road markings, shadows,
foliage, and signage, while still requiring a separate classifier. A static
scene mask solves the actual problem more directly and preserves stopped traffic,
which motion-only segmentation would lose. SAM remains useful as a one-time mask
authoring aid, not as a per-frame dependency.

## Validation on the Supplied Footage

All comparisons used identical source frames and settings unless the tested
parameter itself changed.

### Scene-mask ablation

| View         |                  Without mask | With mask | Result                                                                    |
| ------------ | ----------------------------: | --------: | ------------------------------------------------------------------------- |
| Intersection | 179 high-confidence proposals |       116 | 35% removed; visual review showed mostly balconies, rooftops, and signage |
| Multi Road   | 257 high-confidence proposals |       203 | 21% removed; per-frame runtime improved from 3.13 s to 2.63 s             |

A tighter experimental mask retained only 103 intersection objects and removed
people near road edges and sidewalks. The more permissive validated mask is used
for the submission to favor recall at entry and exit boundaries.

### Tracker ablation on the same 15-frame EDNet clip

| Tracker   | Unique IDs | Observations | Internal missing observations | Same-class overlap pairs |
| --------- | ---------: | -----------: | ----------------------------: | -----------------------: |
| FastTrack |        140 |        1,346 |                           119 |                        0 |
| ByteTrack |        145 |        1,367 |                           143 |                        3 |

FastTrack retained almost the same observation coverage while producing fewer
fragments, fewer internal gaps, and no overlapping same-class track pairs.

### Final 30-second demos

Both demos process 30 continuous source seconds at 5 analyzed frames per second
(150 frames each), rather than evaluating isolated stills.

| View         | Track IDs | Observations | Mean observations/ID | Median track length | IDs present in >=80% of frames | Same-class overlap pairs |
| ------------ | --------: | -----------: | -------------------: | ------------------: | -----------------------------: | -----------------------: |
| Intersection |       351 |       14,022 |                39.95 |                  12 |                             47 |                        2 |
| Multi Road   |       693 |       27,231 |                39.29 |                  14 |                             94 |                       71 |

These are continuity proxies rather than ground-truth MOTA/HOTA claims. The
videos and exported trajectories are included so identity behavior can be
inspected directly.

## Reproduction

Tested locally with Python 3.12, UV, PyTorch CUDA, a GTX 1650 with 4 GB VRAM,
and 8 GB system RAM.

```powershell
uv sync

uv run python main.py dataset/Intersection_Merged.MP4 `
  --backend ednet `
  --model .experiments/EDNet/pretrained/medium.pt `
  --start 120 --duration 30 --stride 6 `
  --mode tiled --tile-size 1280 --image-size 1280 `
  --confidence 0.15 --track-high-confidence 0.35 `
  --tracker fasttrack --output-dir artifacts/submission/l1/intersection_30s
```

The submission archive already includes the attributed EDNet source and selected
Medium checkpoint. The same command is used for `Multi_Road_Merged.MP4`; the
matching scene mask is selected from the video filename.

## Outputs

- `tracked.mp4`: continuous annotated video with boxes, compact IDs, and traces.
- `tracks.csv`: every observation with timestamp, box, center, and ground point.
- `track_summaries.csv`: per-ID entry/exit endpoints, duration, and observation count.
- `summary.json`: exact run configuration, source metadata, metrics, and output paths.

## Limitations and Next Steps

- Scene masks are calibrated to these drone views; camera movement requires a new
  mask or registration to a reference view.
- Extremely small road users remain visually ambiguous. Track-level crop voting
  or an open-vocabulary locator can refine selected uncertain identities.
- Online association cannot guarantee identity across every long occlusion.
  Conservative offline tracklet linking and interpolation are the next step before
  deriving entry-to-exit counts and physical traffic metrics.

## Model Attribution

- EDNet: <https://github.com/zsniko/EDNet>
- Ultralytics tracking implementation: <https://github.com/ultralytics/ultralytics>
