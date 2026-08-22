"""Show shared IDs, measured trails, L2 speeds and L4 queues on short raw clips."""

import argparse
import csv
import json
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

MOTORCYCLE = (47, 206, 255)
QUEUED = (148, 83, 255)
TRAFFIC = (249, 223, 48)
INK = (28, 21, 16)


def text(image, label, anchor, size, color=(255, 255, 255)):
    cv2.putText(
        image, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA
    )


def read_rows(folder):
    frames = defaultdict(list)
    with (folder / "l3/movement_events.csv").open() as ledger:
        events = {int(row["track_id"]) for row in csv.DictReader(ledger)}
    with (
        (folder / "kinematics.csv").open() as source,
        (folder / "l4/bindings.csv").open() as roads,
    ):
        for row, binding in zip(
            csv.DictReader(source), csv.DictReader(roads), strict=True
        ):
            f, i = int(row["source_frame"]), int(row["track_id"])
            if (f, i, row["class_name"]) != (
                int(binding["frame"]),
                int(binding["id"]),
                binding["kind"],
            ):
                raise ValueError("Track, class or frame mismatch")
            speed = binding["estimated_kmh"]
            if row["kinematics_valid"] == "True":
                if not np.isclose(float(speed), float(row["speed_kmh"]), rtol=1e-12):
                    raise ValueError("L2/L4 speed mismatch")
            elif speed:
                raise ValueError("Invalid L2 speed was used")
            point = (float(row["center_x"]), float(row["center_y"]))
            display = row.get("display_class", binding["kind"])
            frames[f].append((i, point, display, binding["queue"], speed))
    return frames, events


def render(video, writer, folder, zoom):
    report = json.loads((folder / "run.json").read_text())
    r = report["recording"]
    frames, events = read_rows(folder)
    trails = defaultdict(lambda: deque(maxlen=24))
    first, last = report["first_frame"], report["last_frame"]
    width, height = r["width"], r["height"]
    size = np.array([width, height]) // zoom
    pts = [p for rows in frames.values() for i, p, _, _, _ in rows if i in events]
    center = np.median(pts, axis=0) if pts else np.array([width, height]) / 2
    origin = np.clip(center - size / 2, 0, [width, height] - size).astype(int)
    x, y = origin
    scale = np.array([1920, 1080]) / size
    if not video.set(cv2.CAP_PROP_POS_FRAMES, first):
        raise ValueError(f"Cannot seek to {first}")
    for f in range(first, last + 1, r["stride"]):
        if f != first:
            for _ in range(r["stride"] - 1):
                if not video.grab():
                    raise ValueError(f"Truncated recording at {f}")
        ok, raw = video.read()
        if not ok or raw.shape[:2] != (height, width):
            raise ValueError(f"Bad frame at {f}")
        crop = raw[y : y + size[1], x : x + size[0]]
        image = cv2.resize(crop, (1920, 1080), interpolation=cv2.INTER_AREA)
        labels = []
        for i, point, kind, queue, speed in frames[f]:
            if kind == "person":
                continue
            pos = tuple(np.rint((point - origin) * scale).astype(int))
            color = QUEUED if queue else MOTORCYCLE if kind == "motorcycle" else TRAFFIC
            trail = trails[i]
            if trail and trail[-1][0] != f - r["stride"]:
                trail.clear()
            trail.append((f, pos))
            if len(trail) > 1:
                path = np.int32([p for _, p in trail])
                cv2.polylines(image, [path], False, INK, 4, cv2.LINE_AA)
                cv2.polylines(image, [path], False, color, 2, cv2.LINE_AA)
            radius = 7 if queue else 5
            cv2.circle(image, pos, radius + 2, INK, -1, cv2.LINE_AA)
            cv2.circle(image, pos, radius, color, -1, cv2.LINE_AA)
            if i in events:
                value = f"#{i} {kind}" + (f"  {float(speed):.1f} km/h" if speed else "")
                labels.append((value, pos, color))
        occupied = []
        for value, (px, py), color in labels:
            w = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0] + 20
            for x0, y0 in (
                (px + 14, py - 46),
                (px - 14 - w, py - 46),
                (px + 14, py + 6),
                (px - 14 - w, py + 6),
            ):
                if x0 < 0 or y0 < 0 or x0 + w > 1920 or y0 + 40 > 1006:
                    continue
                if any(
                    x0 < b and a < x0 + w and abs(y0 - c) < 44 for a, b, c in occupied
                ):
                    continue
                occupied.append((x0, x0 + w, y0))
                cv2.rectangle(image, (x0, y0), (x0 + w, y0 + 40), INK, -1)
                text(image, value, (x0 + 10, y0 + 27), 0.7, color)
                break
        stamp = f * r["seconds_per_nominal_second"] / r["nominal_fps"]
        cv2.rectangle(image, (0, 1012), (1920, 1080), INK, -1)
        for name, x0, color in (
            ("Motorcycle", 38, MOTORCYCLE),
            ("Other vehicle", 307, TRAFFIC),
            ("In queue", 610, QUEUED),
        ):
            cv2.circle(image, (x0, 1046), 8, color, -1, cv2.LINE_AA)
            text(image, name, (x0 + 22, 1056), 0.9)
        text(image, "Movement IDs  /  L2 speed", (887, 1056), 0.86)
        text(
            image,
            f"{int(stamp // 60):02d}:{stamp % 60:04.1f}   /   frame {f}   /   {zoom}x",
            (1410, 1056),
            0.85,
        )
        writer.write(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("windows", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(2)
    video = cv2.VideoCapture(
        str(args.video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2]
    )
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), 5000 / 1001, (1920, 1080)
    )
    try:
        if not writer.isOpened() or not video.isOpened():
            raise OSError("Cannot open video input or output")
        for i, folder in enumerate(args.windows):
            render(video, writer, folder, 1 if i == 0 else 2)
    finally:
        video.release()
        writer.release()


if __name__ == "__main__":
    main()
