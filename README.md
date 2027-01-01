# FH-VH1 · Video Intelligence

Follow a vehicle through a junction, estimate its speed and inspect where it joined a queue. This offline pipeline analyses 4K drone footage for the FlytBase Visual Intelligence Hackathon.

[![Intersection Pulse: drone footage with vehicle trails, a synchronized map and selected vehicle readings](docs/intersection-pulse.webp)](docs/intersection-pulse.mp4)

**[Full-resolution demo (25 s, MP4)](docs/intersection-pulse.mp4)** · [Build the replay](docs/network_replay.md) · [Run the pipeline](docs/level_methods.md) · [Explore experiments](#experiments)

## What the replay shows

Select a qualifying movement on the north-up map. Scrub through the turn and the camera view, vehicle crop and readings follow the same observation. Other detections provide context without inflating movement counts. The replay runs locally; the original footage and generated viewer are not distributed.

| Level | Question | Evidence |
| --- | --- | --- |
| L1 · Tracking | Is this the same vehicle? | Boxes, class votes and ID trails |
| L2 · Motion | How fast is it moving? | Ground positions, velocity, acceleration and validity flags |
| L3 · Movements | Where did it enter and exit? | Crossings, per-vehicle paths and origin–destination counts |
| L4 · Network | Where is traffic building up? | Journeys, section metrics and queue membership by approach |

## Architecture

```mermaid
flowchart LR
    V[4K video] --> D[Tiled EDNet detection]
    D --> C[(Cached proposals)]
    C --> T[L1 · Track and reconcile IDs]
    T --> K[L2 · Project to road plane]
    S[DJI telemetry] --> K
    K --> M[L3 · Movements]
    K --> Q[L4 · Network and queues]
    M --> R[Map and camera replay]
    Q --> R
```

One detection pass feeds both analyses. L3 uses valid speed estimates; L4 can retain observations without a valid speed. Reuse `capture.npz` to compare tracking, display labels, movement rules or queue methods without running the detector again.

## Results and limits

- **Queue detection:** In [three labelled windows](docs/movement_replay.md), the pipeline flagged 12 of 19 positives and none of 23 matched negatives. Three negative labels were unmatched. All seven missed positives were tracked outside the arrival strips.
- **Map alignment:** In a [30-second comparison](docs/detection.md#historical-30-second-comparison), 7,973 vehicle observations had a median distance of 4.58 m to OpenStreetMap road centre lines. This measures alignment, not speed accuracy.
- **Classification:** Ambiguous car/rickshaw tracks display as cars. The [original class evidence](.experiments/spatial-grounding/accuracy/rickshaw.md) is preserved.

These checks cover selected cases, not the entire recording. Camera geometry and approach regions are specific to the junction.

## Quick start

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The project pins CUDA 12.8 builds of PyTorch. From the repository root, inspect the available methods without footage or weights:

```powershell
uv sync --locked --python 3.12
uv run --locked python -m video_intelligence.pipeline --help
```

**With the original Intersection recording**, choose one path:

1. [Run a ten-second tracking and speed example](docs/detection.md) with EDNet Medium and FFmpeg. The L1 output `artifacts/l1/current/tracks.csv` feeds L2 directly.
2. [Run all four levels together](docs/level_methods.md) with the original DJI telemetry and a compatible TensorRT engine. Then [build the offline replay](docs/network_replay.md) from the analysis directory and untrimmed video.

The recording, weights and engine are not bundled. An arbitrary drone video is not a drop-in replacement for the Intersection profile.

## Experiments

| Study | What to compare |
| --- | --- |
| [L1/L2 catalogue](.experiments/l1-l2/README.md) | Detection, tracking, colour and projection trials |
| [Inference benchmarks](.experiments/pybench/README.md) | Tile runners and TensorRT |
| [L3/L4 methods](docs/level_methods.md) | Association, movement and queue alternatives |
| [Spatial grounding](.experiments/spatial-grounding/transfer-oblique/integrated/README.md) | Map alignment and the earlier 720p replay |
| [Movement inspection](docs/movement_replay.md) | Individual crossings and labelled regression checks |

## Attribution

Detection uses [EDNet](https://github.com/zsniko/EDNet). Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), licensed under ODbL 1.0.
