from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


CLASS_COLORS = {
    "person": (38, 168, 255),
    "bicycle": (180, 120, 40),
    "motorcycle": (210, 70, 210),
    "tricycle": (190, 90, 225),
    "car": (70, 205, 90),
    "van": (225, 190, 60),
    "truck": (235, 120, 45),
    "bus": (55, 205, 235),
}
COLOR_CLASSES = {"car", "van", "truck", "bus"}
BACKGROUND_BOX_CLASSES = {"bicycle", "motorcycle", "tricycle", "car", "van", "truck", "bus"}


def select_tracks(data: pd.DataFrame, max_tracks: int) -> set[int]:
    eligible = data[data["kinematics_valid"]].copy()
    summaries = eligible.groupby("track_id").agg(
        class_name=("class_name", lambda values: values.mode().iloc[0]),
        observations=("track_id", "size"),
        max_area=("x1", lambda values: 0.0),
        p95_speed_kmh=("speed_kmh", lambda values: values.quantile(0.95)),
    )
    areas = (
        eligible.assign(area=(eligible["x2"] - eligible["x1"]) * (eligible["y2"] - eligible["y1"]))
        .groupby("track_id")["area"]
        .max()
    )
    summaries["max_area"] = areas
    summaries = summaries[summaries["observations"] >= 15]
    summaries["score"] = (
        np.log1p(summaries["observations"]) * 2
        + np.log1p(summaries["max_area"])
        + summaries["p95_speed_kmh"].clip(upper=45) / 6
        + summaries["class_name"].isin(COLOR_CLASSES).astype(float) * 2
    )
    people = summaries[summaries["class_name"] == "person"].nlargest(
        min(3, max_tracks), "score"
    )
    motorcycle_quota = min(6, max(0, max_tracks - len(people)))
    motorcycles = summaries[summaries["class_name"] == "motorcycle"].nlargest(
        motorcycle_quota, "score"
    )
    reserved = set(people.index) | set(motorcycles.index)
    remaining = summaries[~summaries.index.isin(reserved)].nlargest(
        max(0, max_tracks - len(reserved)), "score"
    )
    return {int(track_id) for track_id in reserved | set(remaining.index)}


def draw_label(frame, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness = 1
    (width, height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    top = max(0, y - height - baseline - 7)
    right = min(frame.shape[1] - 1, x + width + 8)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, top), (right, y), (12, 16, 24), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x, top), (right, y), color, 1)
    cv2.putText(frame, text, (x + 4, y - baseline - 3), font, font_scale, (245, 248, 252), thickness, cv2.LINE_AA)


def render(args: argparse.Namespace) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.kinematics)
    clip_start = float(data["time_seconds"].min()) + args.clip_start
    data = data[data["time_seconds"] >= clip_start].copy()
    if args.duration > 0:
        data = data[data["time_seconds"] < clip_start + args.duration].copy()
    if data.empty:
        raise ValueError("No kinematic observations in the requested clip interval")
    if args.attributes is None:
        data["color"] = "unknown"
        data["color_confidence"] = 0.0
    else:
        attributes = pd.read_csv(args.attributes)
        data = data.merge(
            attributes[["track_id", "color", "color_confidence"]],
            on="track_id",
            how="left",
        )
    selected_tracks = select_tracks(data, args.max_tracks)
    persistent_tracks = set(
        data[data["kinematics_valid"]].groupby("track_id").size().loc[lambda count: count >= 5].index
    )
    selected_data = data[data["track_id"].isin(selected_tracks)].copy()
    selected_data.to_csv(args.output.parent / "l2_demo_objects.csv", index=False)

    rows_by_source_frame = {
        int(frame): group.sort_values("track_id")
        for frame, group in data.groupby("source_frame", sort=True)
    }
    wanted_frames = sorted(rows_by_source_frame)
    if not wanted_frames:
        raise ValueError("No eligible observations to render")

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.video}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, wanted_frames[0])
    output_width, output_height = args.width, round(args.width * 9 / 16)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (output_width, output_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create {args.output}")

    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale_x, scale_y = output_width / source_width, output_height / source_height
    trails: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=30))
    wanted_set = set(wanted_frames)
    source_frame = wanted_frames[0]
    last_frame = wanted_frames[-1]
    written = 0
    while source_frame <= last_frame:
        ok, frame = capture.read()
        if not ok:
            break
        if source_frame in wanted_set:
            output = cv2.resize(frame, (output_width, output_height), interpolation=cv2.INTER_AREA)
            all_frame_rows = rows_by_source_frame[source_frame]
            for _, row in all_frame_rows.iterrows():
                track_id = int(row["track_id"])
                if (
                    not bool(row["kinematics_valid"])
                    or track_id in selected_tracks
                    or track_id not in persistent_tracks
                    or row["class_name"] not in BACKGROUND_BOX_CLASSES
                ):
                    continue
                color = CLASS_COLORS.get(row["class_name"], (160, 160, 160))
                x1 = max(0, min(output_width - 1, round(float(row["x1"]) * scale_x)))
                y1 = max(0, min(output_height - 1, round(float(row["y1"]) * scale_y)))
                x2 = max(0, min(output_width - 1, round(float(row["x2"]) * scale_x)))
                y2 = max(0, min(output_height - 1, round(float(row["y2"]) * scale_y)))
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

            frame_rows = all_frame_rows[all_frame_rows["track_id"].isin(selected_tracks)]
            for _, row in frame_rows.iterrows():
                if not bool(row["kinematics_valid"]):
                    continue
                track_id = int(row["track_id"])
                class_name = row["class_name"]
                color = CLASS_COLORS.get(class_name, (210, 210, 210))
                x1 = max(0, min(output_width - 1, round(float(row["x1"]) * scale_x)))
                y1 = max(0, min(output_height - 1, round(float(row["y1"]) * scale_y)))
                x2 = max(0, min(output_width - 1, round(float(row["x2"]) * scale_x)))
                y2 = max(0, min(output_height - 1, round(float(row["y2"]) * scale_y)))
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                ground_point = (
                    round(float(row["bottom_x"]) * scale_x),
                    round(float(row["bottom_y"]) * scale_y),
                )
                trails[track_id].append(ground_point)
                if len(trails[track_id]) > 1:
                    cv2.polylines(
                        output,
                        [np.asarray(trails[track_id], dtype=np.int32)],
                        False,
                        color,
                        2,
                        cv2.LINE_AA,
                    )
                cv2.circle(output, ground_point, 3, color, -1, cv2.LINE_AA)

                attribute = class_name
                if class_name in COLOR_CLASSES and isinstance(row.get("color"), str):
                    if row["color"] != "unknown":
                        attribute = f"{row['color']} {class_name}"
                acceleration = float(row["acceleration_mps2"])
                label = (
                    f"#{track_id} {attribute} | {float(row['speed_kmh']):.1f} km/h | "
                    f"{acceleration:+.1f} m/s^2"
                )
                draw_label(output, label, x1, y1, color)

            panel = output.copy()
            cv2.rectangle(panel, (12, 12), (700, 112), (8, 12, 20), -1)
            cv2.addWeighted(panel, 0.82, output, 0.18, 0, output)
            cv2.putText(
                output,
                "L2 OBJECT INSIGHT | TELEMETRY-GROUNDED KINEMATICS",
                (24, 37),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (245, 248, 252),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                "thin boxes: additional road users | labels/trails: selected stable tracks",
                (24, 61),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (80, 210, 190),
                1,
                cv2.LINE_AA,
            )
            source_time = float(all_frame_rows["time_seconds"].iloc[0])
            cv2.putText(
                output,
                f"source {source_time:07.2f}s | 24 mm eq | altitude {float(all_frame_rows['relative_altitude_m'].median()):.1f} m",
                (24, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (185, 195, 210),
                1,
                cv2.LINE_AA,
            )
            writer.write(output)
            written += 1
        source_frame += 1

    capture.release()
    writer.release()
    print(f"Rendered {written} frames for {len(selected_tracks)} selected tracks")
    print(args.output.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the telemetry-grounded L2 evidence video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("kinematics", type=Path)
    parser.add_argument("attributes", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tracks", type=int, default=24)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--clip-start", type=float, default=0.0, help="Seconds after the input kinematics begins")
    parser.add_argument("--duration", type=float, default=0.0, help="Output duration; 0 uses the remaining interval")
    render(parser.parse_args())


if __name__ == "__main__":
    main()
