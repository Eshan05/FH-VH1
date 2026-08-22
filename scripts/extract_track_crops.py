from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


COLOR_ELIGIBLE_CLASSES = {"car", "van", "truck", "bus"}


def select_rows(
    tracks: pd.DataFrame,
    max_tracks: int,
    samples_per_track: int,
    min_observations: int,
    min_frame_gap: int,
) -> pd.DataFrame:
    tracks = tracks[tracks["class_name"].isin(COLOR_ELIGIBLE_CLASSES)].copy()
    counts = tracks.groupby("track_id").size()
    tracks = tracks[tracks["track_id"].isin(counts[counts >= min_observations].index)]
    tracks["width"] = tracks["x2"] - tracks["x1"]
    tracks["height"] = tracks["y2"] - tracks["y1"]
    tracks["area"] = tracks["width"] * tracks["height"]
    tracks["crop_score"] = tracks["area"] * tracks["confidence"].clip(lower=0.15)

    ranked_tracks = (
        tracks.groupby("track_id")["crop_score"]
        .max()
        .sort_values(ascending=False)
        .head(max_tracks)
        .index
    )

    selected = []
    for track_id in ranked_tracks:
        candidates = tracks[tracks["track_id"] == track_id].sort_values(
            "crop_score", ascending=False
        )
        chosen_frames: list[int] = []
        for _, row in candidates.iterrows():
            frame = int(row["source_frame"])
            if all(abs(frame - prior) >= min_frame_gap for prior in chosen_frames):
                selected.append(row)
                chosen_frames.append(frame)
            if len(chosen_frames) >= samples_per_track:
                break
    return pd.DataFrame(selected).sort_values(["source_frame", "track_id"])


def padded_crop(frame, row: pd.Series, padding: float):
    frame_height, frame_width = frame.shape[:2]
    width = float(row["x2"] - row["x1"])
    height = float(row["y2"] - row["y1"])
    pad_x = max(8.0, width * padding)
    pad_y = max(8.0, height * padding)
    x1 = max(0, round(float(row["x1"]) - pad_x))
    y1 = max(0, round(float(row["y1"]) - pad_y))
    x2 = min(frame_width, round(float(row["x2"]) + pad_x))
    y2 = min(frame_height, round(float(row["y2"]) + pad_y))
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def make_contact_sheet(records: list[dict], output_path: Path) -> None:
    tile_width, tile_height = 360, 270
    columns = 4
    rows = (len(records) + columns - 1) // columns
    sheet = 255 * np.ones((rows * tile_height, columns * tile_width, 3), dtype="uint8")
    for index, record in enumerate(records):
        image = cv2.imread(str(record["upscaled_path"]))
        if image is None:
            continue
        available_height = tile_height - 42
        scale = min(tile_width / image.shape[1], available_height / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        row_index, column_index = divmod(index, columns)
        left = column_index * tile_width + (tile_width - resized.shape[1]) // 2
        top = row_index * tile_height + 28 + (available_height - resized.shape[0]) // 2
        sheet[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
        label = (
            f"ID {record['track_id']} {record['class_name']} | "
            f"frame {record['source_frame']} | {record['object_width']}x{record['object_height']} px"
        )
        cv2.putText(
            sheet,
            label,
            (column_index * tile_width + 8, row_index * tile_height + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (25, 32, 46),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(output_path), sheet)


def extract(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    raw_dir = output_dir / "raw"
    upscaled_dir = output_dir / "upscaled"
    raw_dir.mkdir(parents=True, exist_ok=True)
    upscaled_dir.mkdir(parents=True, exist_ok=True)

    tracks = pd.read_csv(args.tracks)
    selected = select_rows(
        tracks,
        max_tracks=args.max_tracks,
        samples_per_track=args.samples_per_track,
        min_observations=args.min_observations,
        min_frame_gap=args.min_frame_gap,
    )
    wanted = {int(frame) for frame in selected["source_frame"]}
    rows_by_frame = {
        int(frame): group for frame, group in selected.groupby("source_frame", sort=True)
    }

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.video}")
    first_frame, last_frame = min(wanted), max(wanted)
    capture.set(cv2.CAP_PROP_POS_FRAMES, first_frame)

    records: list[dict] = []
    frame_number = first_frame
    while frame_number <= last_frame:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_number in wanted:
            for _, row in rows_by_frame[frame_number].iterrows():
                crop, bounds = padded_crop(frame, row, args.padding)
                if crop.size == 0:
                    continue
                stem = f"track_{int(row['track_id']):04d}_frame_{frame_number:05d}"
                raw_path = raw_dir / f"{stem}.jpg"
                upscaled_path = upscaled_dir / f"{stem}.jpg"
                cv2.imwrite(str(raw_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 96])
                upscaled = cv2.resize(
                    crop,
                    None,
                    fx=args.upscale,
                    fy=args.upscale,
                    interpolation=cv2.INTER_LANCZOS4,
                )
                cv2.imwrite(str(upscaled_path), upscaled, [cv2.IMWRITE_JPEG_QUALITY, 96])
                records.append(
                    {
                        "track_id": int(row["track_id"]),
                        "class_name": row["class_name"],
                        "source_frame": frame_number,
                        "time_seconds": float(row["time_seconds"]),
                        "confidence": float(row["confidence"]),
                        "object_width": round(float(row["width"]), 2),
                        "object_height": round(float(row["height"]), 2),
                        "object_x1": round(float(row["x1"]), 2),
                        "object_y1": round(float(row["y1"]), 2),
                        "object_x2": round(float(row["x2"]), 2),
                        "object_y2": round(float(row["y2"]), 2),
                        "crop_x1": bounds[0],
                        "crop_y1": bounds[1],
                        "crop_x2": bounds[2],
                        "crop_y2": bounds[3],
                        "raw_path": str(raw_path),
                        "upscaled_path": str(upscaled_path),
                    }
                )
        frame_number += 1
    capture.release()

    index = pd.DataFrame(records).sort_values(["track_id", "source_frame"])
    index.to_csv(output_dir / "crop_index.csv", index=False)
    make_contact_sheet(records, output_dir / "contact_sheet.jpg")
    print(f"Extracted {len(records)} crops from {index['track_id'].nunique()} tracks")
    print(output_dir / "contact_sheet.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract the clearest full-resolution crops per track.")
    parser.add_argument("video", type=Path)
    parser.add_argument("tracks", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-tracks", type=int, default=24)
    parser.add_argument("--samples-per-track", type=int, default=3)
    parser.add_argument("--min-observations", type=int, default=8)
    parser.add_argument("--min-frame-gap", type=int, default=30)
    parser.add_argument("--padding", type=float, default=0.2)
    parser.add_argument("--upscale", type=float, default=4.0)
    extract(parser.parse_args())


if __name__ == "__main__":
    main()
