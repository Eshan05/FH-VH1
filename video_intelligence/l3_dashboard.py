"""Format an L3 result as a static dashboard; do not re-classify its tracks."""

import argparse
import csv
import json
import shutil
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis.l3_analysis import SPEED_EDGES, L3Result, analyze
from .shared.level_config import DEFAULT_PROFILE, L3Config
from .shared.level_inputs import digest, kinematics
from .analysis.movements import DEFAULT_MOVEMENT, MOVEMENT_METHODS

TEMPLATE = Path(__file__).resolve().parents[1] / "dashboard/l3"
ASSETS = ("index.html", "app.js", "styles.css")


def _movement_samples(
    result: L3Result, observations: pd.DataFrame, decisions: Path | None
):
    """Join L4 by source frame and ID, only for the piece L3 actually counted."""
    ticks = {f.processed_frame: j for j, f in enumerate(result.frames)}
    pieces = {c.event.track_id: c.trajectory.frames for c in result.crossings}
    selected = observations[observations.track_id.isin(pieces)]
    rows = {
        (r.track_id, r.processed_frame): r for r in selected.itertuples(index=False)
    }
    samples = {}
    pending = {}
    for i, frames in pieces.items():
        samples[i] = []
        for f in frames:
            row = rows[i, f]
            sample = {
                "index": ticks[f],
                "x": round(float(row.bottom_x), 1),
                "y": round(float(row.bottom_y), 1),
                "tracker": row.class_name,
                "detector": getattr(row, "detector_class_name", None),
                "display": getattr(row, "display_class", row.class_name),
                "basis": getattr(
                    row,
                    "display_basis",
                    "unspecified" if hasattr(row, "display_class") else "tracker",
                ),
                "speedKmh": round(float(row.speed_kmh), 2),
            }
            if all(hasattr(row, k) for k in ("x1", "y1", "x2", "y2")):
                sample["box"] = [
                    round(float(v), 1) for v in (row.x1, row.y1, row.x2, row.y2)
                ]
            samples[i].append(sample)
            pending[row.source_frame, i] = sample
    if decisions is not None and pending:
        with decisions.open(newline="", encoding="utf-8") as stream:
            for decision in csv.DictReader(stream):
                key = int(decision["frame"]), int(decision["id"])
                if key not in pending:
                    continue
                sample = pending[key]
                if "queue" in sample:
                    raise ValueError(f"Duplicate queue decision at {key}")
                sample["queue"] = {
                    "region": decision["queue"],
                    "arrival": decision["arrival"],
                    "extension": decision["extension"],
                }
        if any("queue" not in sample for sample in pending.values()):
            raise ValueError("Missing queue decisions for a qualifying movement")
    return samples


def dashboard_data(
    result: L3Result,
    observations: pd.DataFrame | None = None,
    queues: tuple[str, Path] | None = None,
) -> dict:
    frames = result.metrics()
    config = result.config
    samples = (
        _movement_samples(result, observations, queues[1] if queues else None)
        if observations is not None
        else {}
    )
    event_rows = []
    for crossing in result.crossings:
        event, track = crossing.event, crossing.trajectory
        index = track.frames.searchsorted(event.completion_frame)
        points = track.points[::3].round(1).tolist()
        last = track.points[-1].round(1).tolist()
        if points[-1] != last:
            points.append(last)
        event_rows.append(
            {
                "trackId": int(event.track_id),
                "className": result.display.get(event.track_id, event.class_name),
                "trackerClass": event.class_name,
                "samples": samples.get(event.track_id, []),
                "origin": str(event.origin),
                "destination": str(event.destination),
                "observations": int(event.observations),
                "medianSpeedKmh": round(float(event.median_speed_kmh), 2),
                "completionFrame": int(event.completion_frame),
                "completionTimeSeconds": round(float(track.times[index]), 3),
                "points": points,
            }
        )

    movement_counts = Counter(
        (
            row["origin"],
            row["destination"],
            "pedestrian" if row["className"] == "person" else "vehicle",
        )
        for row in event_rows
    )
    movement_matrix = [
        {
            "origin": origin,
            "destination": destination,
            "mode": mode,
            "count": count,
        }
        for (origin, destination, mode), count in movement_counts.most_common()
    ]

    class_counts = Counter(
        result.display.get(i, name) for i, name in result.persistent.items()
    )
    speed_edges = SPEED_EDGES
    speed_histogram = [
        {
            "label": f"{int(speed_edges[index])}-{int(speed_edges[index + 1])}"
            if np.isfinite(speed_edges[index + 1])
            else f"{int(speed_edges[index])}+",
            "count": int(count),
        }
        for index, count in enumerate(result.speeds)
    ]

    slow_occupancy = [
        {"arm": arm, "median": median, "peak": peak}
        for arm, (median, peak) in result.occupancy.items()
    ]

    vehicle_matrix = [row for row in movement_matrix if row["mode"] == "vehicle"]
    leading_vehicle_count = max((row["count"] for row in vehicle_matrix), default=0)
    leading_vehicle_flows = [
        f"{row['origin']} > {row['destination']}"
        for row in vehicle_matrix
        if row["count"] == leading_vehicle_count
    ]
    peak_slow = int(frames["stopped_or_slow_motor_vehicles"].max())
    median_slow = float(frames["stopped_or_slow_motor_vehicles"].median())
    median_moving = float(frames["moving_motor_vehicles"].median())

    source_start = float(frames["time_seconds"].min())
    fps = (
        1 / frames.time_seconds.diff().median()
        if len(frames) > 1
        else config.recording.nominal_fps
        / config.recording.stride
        / config.recording.seconds_per_nominal_second
    )
    return {
        "meta": {
            "title": "Intersection Pulse",
            "location": config.location,
            "sourceStartSeconds": round(source_start, 3),
            "sourceEndSeconds": round(float(frames["time_seconds"].max()), 3),
            "analyzedFrames": len(frames),
            "samplingFps": round(float(fps), 3),
            "stabilized": result.stabilized,
            "replay": False,
            "imageWidth": config.recording.width,
            "imageHeight": config.recording.height,
            "sourceFrameCount": config.recording.frames,
            "sourceFps": config.recording.nominal_fps
            / config.recording.seconds_per_nominal_second,
            "slowKmh": config.slow_kmh,
            "criteria": asdict(config.criteria),
            "movementMethod": result.method,
            "queueMethod": queues[0] if queues else None,
        },
        "kpis": {
            "persistentTracksSeen": int(frames["unique_seen"].max()),
            "qualifyingMovements": len(event_rows),
            "vehicleMovements": sum(row["className"] != "person" for row in event_rows),
            "pedestrianCrossings": sum(
                row["className"] == "person" for row in event_rows
            ),
            "peakActiveRoadUsers": int(frames["active_road_users"].max()),
            "peakStoppedOrSlow": peak_slow,
            "medianMovingSpeedKmh": round(
                float(frames["median_moving_speed_kmh"].median()), 2
            ),
        },
        "keyFinding": {
            "title": f"{median_slow:g} slow vs {median_moving:g} moving",
            "body": (
                "Median motor vehicle counts per frame. Slow includes parked vehicles. "
                + (
                    f"Top vehicle routes ({leading_vehicle_count} each): {', '.join(leading_vehicle_flows)}."
                    if vehicle_matrix
                    else "No qualifying vehicle movements."
                )
            ),
        },
        "movementMatrix": movement_matrix,
        "events": event_rows,
        "classCounts": dict(class_counts.most_common()),
        "speedHistogram": speed_histogram,
        "slowOccupancyByArm": slow_occupancy,
        "frameSeries": [
            {
                "time": round(float(row.time_seconds - source_start), 3),
                "processedFrame": int(row.processed_frame),
                "sourceFrame": int(row.source_frame),
                "sourceTime": round(float(row.time_seconds), 3),
                "active": int(row.active_road_users),
                "moving": int(row.moving_motor_vehicles),
                "slow": int(row.stopped_or_slow_motor_vehicles),
                "medianSpeed": round(float(row.median_moving_speed_kmh), 2),
                "completed": int(row.completed_movements),
            }
            for row in frames.itertuples(index=False)
        ],
        "interpretation": {
            "medianSlowOrStaticVehicles": round(median_slow, 1),
            "medianMovingVehicles": round(median_moving, 1),
            "disclaimer": (
                "Stopped/slow occupancy is not labelled as queue "
                "until parked vehicles and signal phase are separated. Counts are not annualized."
            ),
        },
    }


def load_data(args) -> dict:
    bundle = args.analysis or args.movements.with_name("l3_analysis.json")
    if args.analysis or bundle.is_file():
        handoff = json.loads(bundle.read_text(encoding="utf-8"))
        if not args.analysis and handoff["sha256"] != [
            digest(p) for p in (args.kinematics, args.movements, args.frame_metrics)
        ]:
            raise ValueError("L3 inputs do not match the analysis handoff")
        if getattr(args, "video", None):
            sidecar = args.video.with_name("l3_analysis.json")
            if sidecar.is_file() and sidecar.resolve() != bundle.resolve():
                rendered = json.loads(sidecar.read_text(encoding="utf-8"))
                if rendered["sha256"] != handoff["sha256"]:
                    raise ValueError(
                        "Rendered video and dashboard refer to different inputs"
                    )
        return handoff["data"]

    # Older replays have only CSVs. Use the same analysis code, then verify
    # both ledgers before presenting anything from a different run.
    report = args.movements.with_name("l3_summary.json")
    metadata = json.loads(report.read_text()) if report.exists() else {}
    config = L3Config.load(args.profile)
    observations = kinematics(args.kinematics, config.recording)
    result = analyze(
        observations,
        args.method or metadata.get("movement_method", DEFAULT_MOVEMENT),
        config,
    )
    for path, expected in (
        (args.movements, result.ledger()),
        (args.frame_metrics, result.metrics()),
    ):
        try:
            pd.testing.assert_frame_equal(
                pd.read_csv(path), expected, check_dtype=False, check_index_type=False
            )
        except AssertionError as exc:
            raise ValueError(f"CSV does not match L3 analysis: {path}") from exc
    return dashboard_data(result, observations)


def write_sample_frames(data: dict, source: Path, dest: Path):
    """Save a clean image once per inspected source frame, never the recording."""
    import cv2

    wanted = sorted(
        {
            data["frameSeries"][s["index"]]["sourceFrame"]
            for event in data["events"]
            for s in event.get("samples", [])
        }
    )
    if not wanted:
        return
    meta = data["meta"]
    width, height = meta["imageWidth"], meta["imageHeight"]
    cap = cv2.VideoCapture(str(source))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if (
            not cap.isOpened()
            or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) != width
            or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != height
            or total <= wanted[-1]
            or total != meta.get("sourceFrameCount", total)
            or not np.isclose(fps, meta.get("sourceFps", fps), atol=0.001)
        ):
            raise ValueError("Use the original full-size recording for sample frames")
        dest.mkdir(parents=True, exist_ok=True)
        size = min(1600, width)
        current = 0
        for frame in wanted:
            if frame - current > 30:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                    raise ValueError(f"Cannot seek to source frame {frame}")
                current = frame
            while current < frame:
                if not cap.grab():
                    raise ValueError(f"Missing source frame {current}")
                current += 1
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Missing source frame {frame}")
            current += 1
            image = cv2.resize(
                image,
                (size, round(height * size / width)),
                interpolation=cv2.INTER_AREA,
            )
            if not cv2.imwrite(
                str(dest / f"{frame}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 90]
            ):
                raise OSError(f"Could not write sample frame {frame}")
    finally:
        cap.release()
    meta["sampleFrames"] = True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the static L3 dashboard data bundle."
    )
    parser.add_argument(
        "--analysis", type=Path, help="L3 analysis JSON instead of the three CSVs"
    )
    parser.add_argument("kinematics", type=Path, nargs="?")
    parser.add_argument("movements", type=Path, nargs="?")
    parser.add_argument("frame_metrics", type=Path, nargs="?")
    parser.add_argument("background", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument(
        "--source-video",
        type=Path,
        help="Original recording for clean, synchronized movement samples (private)",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=DEFAULT_PROFILE,
        help="Profile for pre-handoff CSVs",
    )
    parser.add_argument(
        "--method",
        choices=tuple(MOVEMENT_METHODS),
        help="Movement method for pre-handoff CSVs",
    )
    args = parser.parse_args()
    csvs = (args.kinematics, args.movements, args.frame_metrics)
    if (args.analysis and any(csvs)) or (not args.analysis and not all(csvs)):
        parser.error(
            "Supply --analysis or three CSVs, followed by the background image"
        )
    data = load_data(args)
    data["meta"]["replay"] = bool(args.video)
    if args.video:
        import cv2

        video = cv2.VideoCapture(str(args.video))
        try:
            if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(
                data["frameSeries"]
            ):
                parser.error("Replay requires one video frame per L3 sample")
        finally:
            video.release()

    template = TEMPLATE
    if args.source_video and args.output_dir.resolve() == template:
        parser.error("Write private sample frames to a separate output directory")
    assets = args.output_dir / "assets"
    if args.source_video:
        write_sample_frames(data, args.source_video, assets / "frames")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.output_dir.resolve() != template:
        for filename in ASSETS:
            shutil.copyfile(template / filename, args.output_dir / filename)
    assets.mkdir(parents=True, exist_ok=True)
    if args.video:
        shutil.copyfile(args.video, assets / "pulse.mp4")
    shutil.copyfile(args.background, assets / "intersection.jpg")
    (args.output_dir / "data.js").write_text(
        "window.L3_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    (args.output_dir / "data.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {"output": str(args.output_dir), "events": len(data["events"])}, indent=2
        )
    )


if __name__ == "__main__":
    main()
