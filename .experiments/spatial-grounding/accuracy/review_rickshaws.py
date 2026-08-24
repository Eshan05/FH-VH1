"""Show the old and new enclosed-vehicle observations on the same source frames."""

import argparse
import json
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from video_intelligence.shared.level_config import L4Config
from video_intelligence.shared.level_inputs import digest
from video_intelligence.tracking.tiled import Capture

# Editorial crops only. Neither association nor presentation loads this file.
VIEWS = (
    ("42", "Crossing paths", 1090, 790, 1424),
    ("3297", "Opposing traffic", 200, 1260, 1600),
    ("4770", "Turning at the junction", 1300, 890, 1184),
    ("7505", "Behind the road sign", 2040, 485, 1120),
    ("9300", "Westbound movement", 64, 1413, 1328),
    ("322", "Side by side", 2736, 0, 1104),
)
W, H = 960, 540
INK = (28, 24, 20)
WHITE = (251, 249, 243)
GRAY = (186, 180, 174)
MINT = (187, 249, 69)
AMBER = (90, 202, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA


def text(image, message, x, y, scale=0.65, color=WHITE, weight=1):
    cv2.putText(image, message, (x, y), FONT, scale, color, weight, AA)


def overlaps(rect, other):
    x, y, w, h = rect
    return any(
        x - 3 < a + b and a - 3 < x + w and y - 3 < c + d and c - 3 < y + h
        for a, c, b, d in other
    )


def panel(image, rows, origin, ratio, history, stride):
    trails, anchors = history
    occupied, labels = [], []
    for row in rows:
        if row.display_class not in ("car", "van", "truck", "bus", "tricycle"):
            continue
        box = np.array([[row.x1, row.y1], [row.x2, row.y2]])
        (l, t), (r, b) = np.rint((box - origin) * ratio).astype(int)
        x, y = (l + r) // 2, (t + b) // 2
        i, f = row.track_id, row.source_frame
        trail = trails[i]
        if trail and trail[-1][0] + stride != f:
            trail.clear()
        trail.append((f, (x, y)))
        if not (0 <= x < W and 0 <= y < H):
            continue
        kind = row.display_class
        color = (
            AMBER
            if row.display_basis == "ambiguous"
            else MINT
            if kind == "tricycle"
            else WHITE
        )
        if len(trail) > 1:
            path = np.int32([point for _, point in trail])
            cv2.polylines(image, [path], False, INK, 4, AA)
            cv2.polylines(image, [path], False, color, 2, AA)
        cv2.circle(image, (x, y), 6, INK, -1, AA)
        cv2.circle(image, (x, y), 4, color, -1, AA)
        for a, ax in ((l, 7), (r, -7)):
            for c, cy in ((t, 7), (b, -7)):
                corner = np.int32([(a + ax, c), (a, c), (a, c + cy)])
                cv2.polylines(image, [corner], False, INK, 3, AA)
                cv2.polylines(image, [corner], False, color, 1, AA)
        occupied.append((l, t, r - l, b - t))
        name = "rickshaw" if kind == "tricycle" else kind
        labels.append((color == WHITE, i, f"{name} {i}", color, l, t, r, b))
    for _, i, label, color, l, t, r, b in sorted(labels):
        w = cv2.getTextSize(label, FONT, 0.58, 1)[0][0] + 18
        x, y = (l + r - w) // 2, (t + b) // 2 - 14
        # Keep a label on its previous side until there is an actual collision.
        choices = ((x, t - 33), (x, b + 5), (r + 5, y), (l - w - 5, y))
        for side in sorted(range(4), key=lambda j: j != anchors.get(i)):
            a, c = choices[side]
            a = max(3, min(a, W - w - 3))
            rect = a, c, w, 28
            if c < 3 or c + 28 >= H or overlaps(rect, occupied):
                continue
            occupied.append(rect)
            anchors[i] = side
            cv2.rectangle(image, (a, c), (a + w, c + 28), INK, -1)
            text(image, label, a + 9, c + 20, 0.58, color)
            break


def observations(table):
    result = defaultdict(list)
    for row in table.itertuples(index=False):
        result[row.source_frame].append(row)
    return result


def frames(video, root, rec):
    for chapter, (clip, title, x, y, width) in enumerate(VIEWS, 1):
        folder = root / clip
        manifest = json.loads((folder / "run.json").read_text())
        for key in ("capture.npz", "tracks.csv"):
            if digest(folder / key) != manifest["sha256"][key]:
                raise ValueError(f"Changed {clip}/{key}")
        cap = Capture.load(folder / "capture.npz", rec)
        old = cap.tracks("linked")
        left = observations(
            old.assign(display_class=old.class_name, display_basis="tracker")
        )
        right = observations(pd.read_csv(folder / "tracks.csv"))
        histories = [(defaultdict(lambda: deque(maxlen=14)), {}) for _ in range(2)]
        sequence = cap.alignment[:, 0].astype(int)
        if not video.set(cv2.CAP_PROP_POS_FRAMES, int(sequence[0])):
            raise ValueError(f"Could not seek to {clip}")
        for index, f in enumerate(sequence):
            if index:
                for _ in range(rec.stride - 1):
                    if not video.grab():
                        raise ValueError(f"Missing frame before {f}")
            ok, source = video.read()
            if (
                not ok
                or source.shape[:2] != (rec.height, rec.width)
                or int(video.get(cv2.CAP_PROP_POS_FRAMES)) != f + 1
            ):
                raise ValueError(f"Wrong source frame at {f}")
            crop = source[y : y + width * 9 // 16, x : x + width]
            raw = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA)
            out = np.full((H + 140, W * 2, 3), INK, np.uint8)
            for j, (data, heading) in enumerate(
                ((left, "Previous"), (right, "Updated"))
            ):
                start = j * W
                image = out[70 : 70 + H, start : start + W]
                image[:] = raw
                panel(
                    image,
                    data[f],
                    np.array([x, y]),
                    W / width,
                    histories[j],
                    rec.stride,
                )
                text(out, heading, start + 26, 44, 0.9, WHITE, 2)
            cv2.line(out, (W, 0), (W, H + 70), INK, 3)
            text(
                out,
                f"{chapter:02d} / {len(VIEWS):02d}     {title}",
                245,
                44,
                0.75,
                GRAY,
            )
            stamp = f * rec.seconds_per_nominal_second / rec.nominal_fps
            text(
                out,
                f"{int(stamp // 60):02d}:{stamp % 60:05.2f}    Frame {f}",
                1550,
                44,
                0.75,
            )
            for anchor, color, label in (
                (30, MINT, "Rickshaw"),
                (265, AMBER, "Car fallback"),
                (540, WHITE, "Other enclosed vehicles"),
            ):
                cv2.circle(out, (anchor, H + 104), 7, color, -1, AA)
                text(out, label, anchor + 20, H + 111, 0.7)
            text(
                out,
                "Same detections    /    5 samples per second",
                1340,
                H + 111,
                0.68,
                GRAY,
            )
            cv2.line(
                out,
                (0, H + 138),
                (int(2 * W * (index + 1) / len(sequence)), H + 138),
                MINT,
                3,
            )
            yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rec = L4Config.load().recording
    if args.video.name != rec.video:
        parser.error("Expected the original recording")
    cv2.setNumThreads(2)
    video = cv2.VideoCapture(
        str(args.video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2]
    )
    fps = rec.nominal_fps / (rec.stride * rec.seconds_per_nominal_second)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{2 * W}x{H + 140}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for frame in frames(video, args.study, rec):
                encoder.stdin.write(frame)
        if encoder.returncode:
            raise RuntimeError("ffmpeg encode failed")
    finally:
        video.release()


if __name__ == "__main__":
    main()
