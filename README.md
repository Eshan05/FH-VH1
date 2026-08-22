# Video Intelligence

Quality-focused road-user detection and tracking for the FlytBase Visual
Intelligence Hackathon. The current L1 pipeline analyzes 4K drone video with
aerial-trained EDNet detections, scene masks, tiled inference, FastTrack, class
voting, and trajectory export.

## Setup

```powershell
uv sync
git clone https://github.com/zsniko/EDNet .experiments/EDNet
```

The input videos belong in `dataset/`. Datasets, downloaded weights, previews,
and experiment checkouts are ignored by Git.

## Primary L1 Run

```powershell
uv run python main.py dataset/Intersection_Merged.MP4 `
  --backend ednet `
  --model .experiments/EDNet/pretrained/medium.pt `
  --start 120 --duration 10 --stride 6 `
  --mode tiled --tile-size 1280 --image-size 1280 `
  --confidence 0.15 --track-high-confidence 0.35 `
  --tracker fasttrack --output-dir artifacts/l1/current
```

Use `dataset/Multi_Road_Merged.MP4` for the angled view. The configured scene
mask causes irrelevant tile regions to be skipped automatically. Add
`--show-roi` only when validating the mask.

The run writes:

- `tracked.mp4`: annotated preview with persistent IDs and traces.
- `tracks.csv`: full-resolution boxes, ground points, timestamps, and classes.
- `track_summaries.csv`: per-ID first/last ground points, duration, and observations.
- `summary.json`: configuration, runtime, track counts, and output paths.

Inspect continuity and duplicate-track proxies with:

```powershell
uv run python -m scripts.analyze_tracks artifacts/l1/current/tracks.csv
```

YOLO26m remains available as the generic control by omitting `--backend ednet`
and using `--model yolo26m.pt`.
