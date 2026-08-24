"""Optional OpenCV presentation of an already-computed L3 result."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from dataclasses import replace

import cv2
import numpy as np
import pandas as pd

from ..analysis.l3_analysis import FrameMetrics, L3Result, active_frames, modal_counts
from ..shared.level_config import L3Config
from ..analysis.movements import VEHICLE_CLASSES, Crossing, Movement

CLASS_COLORS = {
    "person": (35, 170, 255),
    "bicycle": (210, 150, 55),
    "motorcycle": (215, 70, 215),
    "tricycle": (190, 95, 225),
    "car": (70, 205, 90),
    "van": (225, 190, 60),
    "truck": (235, 120, 45),
    "bus": (55, 205, 235),
}
HIGHLIGHTS = (
    (45, 220, 245),
    (245, 238, 65),
    (135, 141, 255),
    (120, 255, 153),
    (252, 167, 245),
)


def select_detail_tracks(
    data: pd.DataFrame, movements: list[Movement], maximum: int, minimum_samples: int
) -> set[int]:
    summary = data.groupby("track_id").agg(
        observations=("track_id", "size"),
        p95_speed=("speed_kmh", lambda values: values.quantile(0.95)),
    )
    summary = summary[summary["observations"] >= minimum_samples]
    summary["score"] = (
        np.log1p(summary["observations"]) + summary["p95_speed"].clip(upper=45) / 8
    )
    summary["crossing"] = summary.index.isin({m.track_id for m in movements})
    return set(summary.nlargest(maximum, ["crossing", "score"]).index)


def translucent_rectangle(
    frame: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    x, y = top_left
    right, bottom = bottom_right
    region = frame[y : bottom + 1, x : right + 1]
    cv2.addWeighted(
        np.full_like(region, color), alpha, region, 1 - alpha, 0, dst=region
    )


def put_text(
    frame: np.ndarray,
    value: str,
    position: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = (240, 244, 250),
    thickness: int = 1,
    max_width: int | None = None,
) -> None:
    if max_width:
        (width, _), _ = cv2.getTextSize(
            value, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        if width > max_width:
            scale *= max_width / width
    cv2.putText(
        frame,
        value,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_density(
    frame: np.ndarray,
    history: deque[np.ndarray],
    output_width: int,
    output_height: int,
) -> None:
    density_width, density_height = (
        max(1, output_width // 4),
        max(1, output_height // 4),
    )
    density = np.zeros((density_height, density_width), dtype=np.float32)
    for age, points in enumerate(reversed(history)):
        strength = max(0.2, 1.0 - age / max(1, len(history)))
        for x, y in points:
            cv2.circle(density, (round(x / 4), round(y / 4)), 5, strength, -1)
    density = cv2.GaussianBlur(density, (0, 0), 7)
    positive = density[density > 0.01]
    if positive.size == 0:
        return
    scale = float(np.quantile(positive, 0.97))
    normalized = np.clip(density / max(scale, 1e-6), 0, 1)
    heat = cv2.applyColorMap(np.uint8(normalized * 255), cv2.COLORMAP_TURBO)
    heat = cv2.resize(
        heat, (output_width, output_height), interpolation=cv2.INTER_LINEAR
    )
    mask = cv2.resize(
        np.uint8(normalized > 0.08),
        (output_width, output_height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    blended = cv2.addWeighted(frame, 0.78, heat, 0.22, 0)
    frame[mask] = blended[mask]


def draw_arm_markers(
    frame: np.ndarray, scale_x: float, scale_y: float, config: L3Config, unit: float
) -> None:
    center = np.array([config.center[0] * scale_x, config.center[1] * scale_y])
    for name, vector in zip(config.names, config.vectors, strict=True):
        marker = center + np.array(
            [vector[0] * 920 * scale_x, vector[1] * 920 * scale_y]
        )
        perpendicular = np.array([-vector[1] * 90 * scale_x, vector[0] * 90 * scale_y])
        start = tuple(np.rint(marker - perpendicular).astype(int))
        end = tuple(np.rint(marker + perpendicular).astype(int))
        weight = max(1, round(unit))
        cv2.line(frame, start, end, (70, 210, 190), weight, cv2.LINE_AA)
        text_position = (
            max(1, round(marker[0] - 32 * unit)),
            max(round(18 * unit), round(marker[1] - 8 * unit)),
        )
        put_text(frame, name, text_position, 0.36 * unit, (20, 28, 32), weight * 3)
        put_text(frame, name, text_position, 0.36 * unit, (100, 235, 210), weight)


def draw_panel(
    frame: np.ndarray,
    stats: FrameMetrics,
    movement_counts: Counter,
    pedestrian_crossings: int,
    location: str,
    unit: float,
) -> None:
    # Design coordinates are relative to a 720p viewport, not the source camera.
    def point(x, y):
        return round(x * unit), round(y * unit)

    muted = (188, 199, 210)
    accent = (104, 229, 206)
    white = (244, 248, 251)
    weight = max(1, round(unit))

    def label(value, x, y, size=0.37, color=white, width=300):
        put_text(
            frame,
            str(value),
            point(x, y),
            size * unit,
            color,
            weight,
            round(width * unit),
        )

    translucent_rectangle(frame, point(12, 12), point(346, 425), (12, 20, 23), 0.90)
    cv2.line(frame, point(12, 12), point(346, 12), accent, max(1, round(2 * unit)))
    label("INTERSECTION PULSE", 26, 39, 0.52)
    label(f"{stats.time_seconds:.2f} s", 246, 39, 0.42, accent, 86)
    label(location.split(",")[0].upper() + "  /  AGGREGATE REPLAY", 26, 59, 0.35, muted)
    metrics = [
        ("ACTIVE", stats.active),
        ("SEEN", stats.seen),
        ("OD DONE", stats.completed),
        ("MOVING", stats.moving),
        ("STOP/SLOW", stats.slow),
        ("KM/H MEDIAN", f"{stats.median_speed:.1f}"),
    ]
    for index, (key, value) in enumerate(metrics):
        x, y = 26 + index % 3 * 104, 87 + index // 3 * 51
        label(key, x, y, 0.35, muted, 96)
        label(value, x, y + 23, 0.62, white, 96)

    label("ACTIVE BY MODE", 26, 190, 0.39, accent)
    colors = {
        "2/3-WHEEL": (215, 100, 219),
        "LIGHT": (90, 209, 106),
        "HEAVY": (235, 152, 68),
        "PERSON": (35, 170, 255),
    }
    maximum = max(1, *stats.modal.values())
    for index, (name, count) in enumerate(stats.modal.items()):
        y = 211 + index * 21
        label(name, 26, y, 0.35, muted, 81)
        cv2.rectangle(frame, point(111, y - 9), point(290, y), (54, 65, 71), -1)
        if count:
            cv2.rectangle(
                frame,
                point(111, y - 9),
                point(111 + 179 * count / maximum, y),
                colors[name],
                -1,
            )
        label(count, 300, y, width=32)

    label("VEHICLE MOVEMENTS", 26, 303, 0.39, accent)
    if not movement_counts:
        label("Awaiting completed traversals", 26, 328, color=muted)
    for index, ((origin, destination), count) in enumerate(
        movement_counts.most_common(3)
    ):
        y = 328 + index * 23
        label(f"{origin} > {destination}", 26, y, width=260)
        label(count, 300, y, width=32)
    cv2.line(frame, point(26, 388), point(332, 388), (76, 86, 91), weight)
    label("PEDESTRIAN ARM CHANGES", 26, 411, color=muted)
    label(pedestrian_crossings, 300, 411, color=colors["PERSON"], width=32)


def draw_crossings(
    frame: np.ndarray,
    recent: deque[tuple[Crossing, tuple[int, int, int]]],
    tick: int,
    display: dict[int, str],
    scale: np.ndarray,
    unit: float,
) -> None:
    """Keep simultaneous and overlapping highlights distinct until each expires."""
    if not recent:
        return
    height, width = frame.shape[:2]
    columns = 1 if len(recent) <= 4 else 2
    rows = (len(recent) + columns - 1) // columns
    size = min(unit, height * 0.30 / (rows * 32 + 10))
    left = max(round(358 * unit), (width - round(460 * columns * size)) // 2)
    # Leave the bottom clear: paused browser players draw controls there.
    top = round(12 * unit)
    bottom = top + round((rows * 32 + 10) * size)
    for crossing, color in recent:
        points = np.rint(crossing.trajectory.through(tick) * scale).astype(np.int32)
        for ink, weight in (((16, 24, 29), 6), (color, 3)):
            cv2.polylines(
                frame, [points], False, ink, max(1, round(weight * unit)), cv2.LINE_AA
            )
            cv2.circle(
                frame,
                tuple(points[-1]),
                max(1, round((weight + 1) * unit)),
                ink,
                -1,
                cv2.LINE_AA,
            )

    right = min(width - 1, left + round(460 * columns * size))
    translucent_rectangle(frame, (left, top), (right, bottom), (12, 20, 23), 0.92)
    for index, (crossing, color) in enumerate(recent):
        event = crossing.event
        name = display.get(event.track_id, event.class_name)
        x = left + round((index % columns * 460 + 12) * size)
        y = top + round((index // columns * 32 + 26) * size)
        cv2.rectangle(
            frame,
            (x, y - round(15 * size)),
            (x + round(5 * size), y + round(2 * size)),
            color,
            -1,
        )
        weight = max(1, round(1.3 * size))
        # A retained trail is context, not another completion on this tick.
        is_new = tick == event.completion_frame
        put_text(
            frame,
            "+1" if is_new else "RECENT",
            (x + round(15 * size), y),
            (0.49 if is_new else 0.32) * size,
            color if is_new else (179, 190, 197),
            weight,
            round(44 * size),
        )
        put_text(
            frame,
            f"{event.origin} > {event.destination}",
            (x + round(69 * size), y),
            0.49 * size,
            color,
            weight,
            round(190 * size),
        )
        put_text(
            frame,
            f"#{event.track_id}  {name}",
            (x + round(270 * size), y),
            0.48 * size,
            (245, 248, 252),
            weight,
            round(165 * size),
        )


def render_video(args: argparse.Namespace, data: pd.DataFrame, result: L3Result):
    config = result.config
    paths = result.crossings
    detail_tracks = select_detail_tracks(
        data,
        [c.event for c in paths],
        args.max_detail_tracks,
        config.criteria.minimum_observations,
    )
    with ExitStack() as resources:
        capture = cv2.VideoCapture(str(args.video))
        resources.callback(capture.release)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open {args.video}")
        source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (source_width, source_height) != (
            config.recording.width,
            config.recording.height,
        ):
            raise ValueError("Video dimensions do not match the L3 profile")
        source_frame = result.frames[0].source_frame
        capture.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
        output_width = args.width
        output_height = max(2, 2 * round(args.width * source_height / source_width / 2))
        writer = cv2.VideoWriter(
            str(args.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            args.fps or config.recording.nominal_fps / config.recording.stride,
            (output_width, output_height),
        )
        resources.callback(writer.release)
        if not writer.isOpened():
            raise RuntimeError(f"Could not create {args.output}")
        scale_x, scale_y = output_width / source_width, output_height / source_height
        scale = np.array([scale_x, scale_y])
        unit = min(output_width / 1280, output_height / 720)
        density_history: deque[np.ndarray] = deque(maxlen=20)
        trails: dict[int, deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=40)
        )
        last_seen = {}
        counts = Counter()
        pedestrians = 0
        completed = 0
        recent = deque()
        for stats, (wanted, processed_frame, _, active) in zip(
            result.frames, active_frames(data, result.persistent), strict=True
        ):
            while source_frame < wanted:
                if not capture.grab():
                    raise RuntimeError(f"Video ended before source frame {wanted}")
                source_frame += 1
            ok, frame = capture.read()
            if not ok or wanted != stats.source_frame:
                raise RuntimeError(f"Video or metrics unavailable for frame {wanted}")
            if stats is result.frames[0] and not cv2.imwrite(
                str(args.output.parent / "reference.jpg"), frame
            ):
                raise OSError("Could not write reference image")
            output = cv2.resize(
                frame, (output_width, output_height), interpolation=cv2.INTER_AREA
            )
            vehicle_points = (
                active[active["class_name"].isin(VEHICLE_CLASSES)][
                    ["bottom_x", "bottom_y"]
                ].to_numpy(float)
                * scale
            )
            density_history.append(vehicle_points)
            draw_density(output, density_history, output_width, output_height)
            draw_arm_markers(output, scale_x, scale_y, config, unit)

            for _, row in active.iterrows():
                track_id = int(row["track_id"])
                class_name = result.display.get(track_id, str(row["class_name"]))
                color = CLASS_COLORS.get(class_name, (170, 170, 170))
                x1 = max(0, min(output_width - 1, round(float(row["x1"]) * scale_x)))
                y1 = max(0, min(output_height - 1, round(float(row["y1"]) * scale_y)))
                x2 = max(0, min(output_width - 1, round(float(row["x2"]) * scale_x)))
                y2 = max(0, min(output_height - 1, round(float(row["y2"]) * scale_y)))
                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2 if track_id in detail_tracks else 1,
                    cv2.LINE_AA,
                )
                if track_id in detail_tracks:
                    point = (
                        round(float(row["bottom_x"]) * scale_x),
                        round(float(row["bottom_y"]) * scale_y),
                    )
                    tick = (source_frame, row.get("segment_id", 0))
                    if last_seen.get(track_id) != (
                        source_frame - config.recording.stride,
                        tick[1],
                    ):
                        trails[track_id].clear()
                    last_seen[track_id] = tick
                    trails[track_id].append(point)
                    if len(trails[track_id]) > 1:
                        cv2.polylines(
                            output,
                            [np.asarray(trails[track_id], dtype=np.int32)],
                            False,
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                    label = f"#{track_id}"
                    if row.get("display_basis", "tracker") != "tracker":
                        label += f" {class_name}"
                    pos = (x1, max(round(14 * unit), y1 - round(4 * unit)))
                    put_text(
                        output,
                        label,
                        pos,
                        0.32 * unit,
                        (20, 25, 27),
                        max(2, round(3 * unit)),
                    )
                    put_text(
                        output, label, pos, 0.32 * unit, color, max(1, round(unit))
                    )

            while completed < stats.completed:
                event = paths[completed].event
                recent.append(
                    (paths[completed], HIGHLIGHTS[completed % len(HIGHLIGHTS)])
                )
                if event.class_name == "person":
                    pedestrians += 1
                else:
                    counts[event.origin, event.destination] += 1
                completed += 1
            while recent and processed_frame - recent[0][0].event.completion_frame > 4:
                recent.popleft()
            draw_crossings(output, recent, processed_frame, result.display, scale, unit)

            if result.display:
                shown = active.assign(class_name=active.display_class)
                stats = replace(stats, modal=modal_counts(shown))
            draw_panel(output, stats, counts, pedestrians, config.location, unit)
            writer.write(output)
            source_frame += 1
