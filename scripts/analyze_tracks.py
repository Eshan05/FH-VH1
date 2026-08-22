from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def iou(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    intersection_width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    intersection_height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = intersection_width * intersection_height
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize L1 track continuity and overlap.")
    parser.add_argument("csv_path")
    parser.add_argument("--duplicate-iou", type=float, default=0.50)
    args = parser.parse_args()

    track_frames: dict[int, list[int]] = defaultdict(list)
    frame_rows: dict[int, list[tuple[int, str, tuple[float, ...]]]] = defaultdict(list)
    with Path(args.csv_path).open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            track_id = int(row["track_id"])
            frame = int(row["processed_frame"])
            box = tuple(float(row[name]) for name in ("x1", "y1", "x2", "y2"))
            track_frames[track_id].append(frame)
            frame_rows[frame].append((track_id, row["class_name"], box))

    if not frame_rows:
        raise ValueError(f"No track rows found in {args.csv_path}")

    lengths = [len(frames) for frames in track_frames.values()]
    total_frames = max(frame_rows)
    gap_count = sum(
        max(0, later - earlier - 1)
        for frames in track_frames.values()
        for earlier, later in zip(frames, frames[1:])
    )
    duplicate_pairs = 0
    duplicate_frames: set[int] = set()
    for frame, rows in frame_rows.items():
        for index, (_, class_name, box) in enumerate(rows):
            for _, other_class, other_box in rows[index + 1 :]:
                if class_name == other_class and iou(box, other_box) >= args.duplicate_iou:
                    duplicate_pairs += 1
                    duplicate_frames.add(frame)

    starts = Counter(min(frames) for frames in track_frames.values())
    summary = {
        "csv": str(Path(args.csv_path).resolve()),
        "processed_frames": total_frames,
        "unique_tracks": len(track_frames),
        "observations": sum(lengths),
        "observations_per_track": round(statistics.mean(lengths), 3),
        "median_track_length": statistics.median(lengths),
        "tracks_seen_once": sum(length == 1 for length in lengths),
        "tracks_seen_at_least_80_percent": sum(
            length >= total_frames * 0.8 for length in lengths
        ),
        "missing_observations_inside_tracks": gap_count,
        "same_class_overlap_pairs": duplicate_pairs,
        "frames_with_same_class_overlap": len(duplicate_frames),
        "new_tracks_by_frame": dict(sorted(starts.items())),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
