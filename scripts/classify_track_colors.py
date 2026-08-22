from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def color_bucket(hue: np.ndarray, saturation: np.ndarray, value: np.ndarray) -> np.ndarray:
    buckets = np.full(hue.shape, "unknown", dtype=object)
    chromatic = (saturation >= 65) & (value >= 45)
    buckets[(~chromatic) & (value >= 185)] = "white"
    buckets[(~chromatic) & (value <= 65)] = "black/dark gray"
    buckets[(~chromatic) & (value > 65) & (value < 185)] = "silver/gray"
    buckets[chromatic & ((hue < 9) | (hue >= 170))] = "red"
    buckets[chromatic & (hue >= 9) & (hue < 18)] = "orange/brown"
    buckets[chromatic & (hue >= 18) & (hue < 35)] = "yellow"
    buckets[chromatic & (hue >= 35) & (hue < 85)] = "green"
    buckets[chromatic & (hue >= 85) & (hue < 135)] = "blue"
    buckets[chromatic & (hue >= 135) & (hue < 170)] = "red"
    return buckets


def classify_crop(row: pd.Series) -> tuple[str, float, int]:
    image = cv2.imread(str(row["raw_path"]))
    if image is None:
        return "unknown", 0.0, 0
    x1 = max(0, round(float(row["object_x1"]) - float(row["crop_x1"])))
    y1 = max(0, round(float(row["object_y1"]) - float(row["crop_y1"])))
    x2 = min(image.shape[1], round(float(row["object_x2"]) - float(row["crop_x1"])))
    y2 = min(image.shape[0], round(float(row["object_y2"]) - float(row["crop_y1"])))
    object_crop = image[y1:y2, x1:x2]
    if object_crop.size == 0:
        return "unknown", 0.0, 0

    height, width = object_crop.shape[:2]
    ellipse = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(
        ellipse,
        (width // 2, height // 2),
        (max(1, round(width * 0.4)), max(1, round(height * 0.4))),
        0,
        0,
        360,
        255,
        -1,
    )
    hsv = cv2.cvtColor(object_crop, cv2.COLOR_BGR2HSV)
    pixels = hsv[ellipse > 0]
    if len(pixels) < 20:
        return "unknown", 0.0, len(pixels)
    buckets = color_bucket(pixels[:, 0], pixels[:, 1], pixels[:, 2])
    labels, counts = np.unique(buckets, return_counts=True)
    totals = dict(zip(labels.tolist(), counts.tolist(), strict=True))

    chromatic_labels = ["red", "orange/brown", "yellow", "green", "blue"]
    chromatic_winner = max(chromatic_labels, key=lambda label: totals.get(label, 0))
    chromatic_share = totals.get(chromatic_winner, 0) / len(pixels)
    if chromatic_share >= 0.25:
        winner = chromatic_winner
        confidence = chromatic_share
    else:
        neutral_labels = ["white", "black/dark gray", "silver/gray"]
        winner = max(neutral_labels, key=lambda label: totals.get(label, 0))
        neutral_count = sum(totals.get(label, 0) for label in neutral_labels)
        confidence = totals.get(winner, 0) / max(1, neutral_count)

    if winner == "green":
        full_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        outside = np.ones(image.shape[:2], dtype=bool)
        outside[y1:y2, x1:x2] = False
        surrounding = full_hsv[outside]
        if len(surrounding):
            green_surrounding = (
                (surrounding[:, 0] >= 35)
                & (surrounding[:, 0] < 85)
                & (surrounding[:, 1] >= 65)
                & (surrounding[:, 2] >= 45)
            ).mean()
            if green_surrounding >= 0.12:
                return "unknown", 0.0, len(pixels)
    return winner, round(float(confidence), 3), len(pixels)


def classify(args: argparse.Namespace) -> None:
    crops = pd.read_csv(args.crop_index)
    crop_records = []
    votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for _, row in crops.iterrows():
        label, confidence, pixel_count = classify_crop(row)
        weight = max(1.0, float(row["object_width"]) * float(row["object_height"]))
        weight *= max(0.15, float(row["confidence"])) * confidence
        votes[int(row["track_id"])][label] += weight
        crop_records.append(
            {
                "track_id": int(row["track_id"]),
                "class_name": row["class_name"],
                "source_frame": int(row["source_frame"]),
                "color": label,
                "color_confidence": confidence,
                "sampled_pixels": pixel_count,
                "evidence_crop": row["upscaled_path"],
            }
        )

    track_records = []
    for track_id, color_votes in sorted(votes.items()):
        winner = max(color_votes, key=color_votes.get)
        total = sum(color_votes.values())
        track_crops = crops[crops["track_id"] == track_id]
        track_records.append(
            {
                "track_id": track_id,
                "class_name": track_crops["class_name"].mode().iloc[0],
                "color": winner,
                "color_confidence": round(color_votes[winner] / max(total, 1e-6), 3),
                "evidence_samples": len(track_crops),
                "evidence_frames": ",".join(str(int(value)) for value in track_crops["source_frame"]),
            }
        )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(crop_records).to_csv(output_dir / "crop_colors.csv", index=False)
    pd.DataFrame(track_records).to_csv(output_dir / "track_attributes.csv", index=False)
    print(f"Classified colours for {len(track_records)} vehicle tracks")
    print(pd.DataFrame(track_records)["color"].value_counts().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate coarse colour labels over track crops.")
    parser.add_argument("crop_index", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    classify(parser.parse_args())


if __name__ == "__main__":
    main()
