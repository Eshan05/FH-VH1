from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_ednet import EDNet, draw, predict_tiles
from video_intelligence.l1 import filter_to_roi, load_roi_polygons


MOTOR_CLASSES = {"car", "van", "bus", "truck", "motor", "motorcycle", "tricycle"}
ROAD_USER_CLASSES = MOTOR_CLASSES | {
    "people",
    "person",
    "pedestrian",
    "bicycle",
    "awning-tricycle",
}


def sample_times(duration: float, step: float, margin: float) -> list[float]:
    last = max(0.0, duration - margin)
    return [float(value) for value in np.arange(0.0, last + 0.01, step)]


def rolling_windows(rows: list[dict[str, object]], seconds: float) -> list[dict[str, object]]:
    windows: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        start = float(row["time_seconds"])
        selected = [
            item
            for item in rows[index:]
            if float(item["time_seconds"]) < start + seconds
        ]
        if len(selected) < 3:
            continue
        motor_counts = np.array([int(item["motor_count"]) for item in selected])
        road_counts = np.array([int(item["road_user_count"]) for item in selected])
        windows.append(
            {
                "start_seconds": start,
                "end_seconds": min(start + seconds, float(rows[-1]["time_seconds"])),
                "samples": len(selected),
                "mean_motor_count": round(float(motor_counts.mean()), 2),
                "median_motor_count": round(float(np.median(motor_counts)), 2),
                "min_motor_count": int(motor_counts.min()),
                "max_motor_count": int(motor_counts.max()),
                "mean_road_user_count": round(float(road_counts.mean()), 2),
                "score": round(
                    float(motor_counts.mean() + 0.25 * road_counts.mean()), 3
                ),
            }
        )
    return sorted(windows, key=lambda item: float(item["score"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sparsely rank traffic-heavy windows using the selected L1 detector."
    )
    parser.add_argument("video")
    parser.add_argument("--weights", default=".experiments/EDNet/pretrained/medium.pt")
    parser.add_argument("--step", type=float, default=10.0)
    parser.add_argument("--window", type=float, default=30.0)
    parser.add_argument("--margin", type=float, default=2.0)
    parser.add_argument("--rank-confidence", type=float, default=0.25)
    parser.add_argument("--tile-size", type=int, default=1280)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--max-detections", type=int, default=1000)
    parser.add_argument("--device", default="0")
    parser.add_argument("--roi-config", default="configs/l1_rois.json")
    parser.add_argument("--output-dir", default="artifacts/l3/traffic_window_scan")
    args = parser.parse_args()

    video_path = Path(args.video)
    output_dir = Path(args.output_dir)
    preview_dir = output_dir / "previews"
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(video_path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rois = load_roi_polygons(args.roi_config, video_path.name, width, height)

    started = time.perf_counter()
    model = EDNet(args.weights)
    rows: list[dict[str, object]] = []
    try:
        for timestamp in sample_times(duration, args.step, args.margin):
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = capture.read()
            if not ok:
                continue
            inference_started = time.perf_counter()
            detections = filter_to_roi(predict_tiles(model, frame, args), rois)
            confident = detections.scores >= args.rank_confidence
            ranked = type(detections)(
                detections.boxes[confident],
                detections.scores[confident],
                detections.classes[confident],
            )
            names = [model.names[int(class_id)] for class_id in ranked.classes]
            counts = Counter(names)
            row = {
                "time_seconds": round(timestamp, 3),
                "frame": int(round(timestamp * fps)),
                "motor_count": sum(counts[name] for name in MOTOR_CLASSES),
                "road_user_count": sum(counts[name] for name in ROAD_USER_CLASSES),
                "all_roi_detections": len(ranked),
                "counts": dict(sorted(counts.items())),
                "inference_seconds": round(time.perf_counter() - inference_started, 3),
            }
            rows.append(row)
            preview = draw(frame, ranked, model.names, 1280)
            cv2.putText(
                preview,
                f"t={timestamp:.0f}s  motor={row['motor_count']}  road users={row['road_user_count']}",
                (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(preview_dir / f"t{timestamp:06.1f}.jpg"), preview)
            print(
                f"{timestamp:6.1f}s: motor={row['motor_count']:3d}, "
                f"road_users={row['road_user_count']:3d}"
            )
    finally:
        capture.release()

    windows = rolling_windows(rows, args.window)
    summary = {
        "video": str(video_path.resolve()),
        "duration_seconds": round(duration, 3),
        "sample_step_seconds": args.step,
        "window_seconds": args.window,
        "rank_confidence": args.rank_confidence,
        "samples": rows,
        "ranked_windows": windows,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (output_dir / "scan.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "samples.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "time_seconds",
                "frame",
                "motor_count",
                "road_user_count",
                "all_roi_detections",
                "inference_seconds",
            ),
        )
        writer.writeheader()
        writer.writerows(
            {key: row[key] for key in writer.fieldnames} for row in rows
        )
    print("\nTop windows:")
    print(json.dumps(windows[:10], indent=2))


if __name__ == "__main__":
    main()
