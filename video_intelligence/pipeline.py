"""Run one tiled tracking window through L2 kinematics, L3 and L4."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import l2, l3, l4
from .shared.level_config import DEFAULT_PROFILE, L3Config, L4Config, Recording
from .shared.level_inputs import digest, kinematics
from .analysis.movements import DEFAULT_MOVEMENT, MOVEMENT_METHODS
from .analysis.queue_methods import DEFAULT_QUEUE, QUEUE_METHODS
from .shared.road_geometry import RoadGeometry
from .tracking.tiled import TRACKING, Capture, acquire
from .tracking.tracking_methods import DEFAULT_TRACKING
from .tracking.vehicle_labels import DEFAULT_VEHICLE_LABELS, LABEL_METHODS, present


def project(
    tracks, telemetry: Path, dest: Path, recording: Recording, frames: np.ndarray
):
    """Use L2's projection and smoothing without requiring a track at the reference."""
    config = l2.ProjectionConfig(
        frame_width=recording.width, frame_height=recording.height
    )
    poses = l2.parse_telemetry(telemetry, config)
    reference_time = (
        recording.reference
        * recording.seconds_per_nominal_second
        / recording.nominal_fps
    )
    distance = (poses.time_seconds - reference_time).abs()
    pose = poses.iloc[distance.argmin()]
    if distance.min() > 0.05:
        raise ValueError("Missing camera telemetry at the registration reference")
    transforms = dest / "transforms.txt"
    stable, _ = l2.stabilize_track_points(tracks, transforms, recording.reference)
    aligned = l2.nearest_telemetry(stable, poses)
    projected = l2.project_ground_points(aligned, config, pose)
    result = l2.calculate_kinematics(projected, config)
    # L2 excludes invalid ground rays. Retain their image observations for L4
    # without assigning them a speed or treating them as stopped in L3.
    rejected = projected.loc[~projected.projection_valid]
    if len(rejected):
        result = pd.concat(
            [result, rejected.assign(kinematics_valid=False)], ignore_index=True
        ).sort_values(["processed_frame", "track_id"])
    if not result.kinematics_valid.any():
        raise ValueError(
            "No valid L2 kinematics; use a longer window with sustained tracks"
        )
    summaries = l2.summarize_tracks(result)
    result.to_csv(dest / "kinematics.csv", index=False)
    summaries.to_csv(dest / "kinematic_track_summaries.csv", index=False)
    metadata = {
        "method": "L2 reference-pose pinhole projection of registered bottom points",
        "config": asdict(config),
        "stabilization": {
            "transforms": transforms.name,
            "transforms_relative_to": "summary",
            "sample_window": [int(frames[0]), int(frames[-1])],
            "reference_source_frame": recording.reference,
            "reference_time_seconds": float(pose.time_seconds),
        },
        "telemetry_records": len(poses),
        "track_observations": len(result),
        "invalid_projections": len(rejected),
        "valid_kinematic_observations": int(result.kinematics_valid.sum()),
        "tracks_with_kinematics": len(summaries),
    }
    (dest / "kinematics_summary.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def run(
    capture: Capture,
    telemetry: Path,
    dest: Path,
    tracking: str = DEFAULT_TRACKING,
    profile: Path = DEFAULT_PROFILE,
    vehicle_labels: str = DEFAULT_VEHICLE_LABELS,
    *,
    movement_method: str = DEFAULT_MOVEMENT,
    queue_method: str = DEFAULT_QUEUE,
):
    if dest.exists():
        raise FileExistsError(dest)
    if movement_method not in MOVEMENT_METHODS:
        raise ValueError(f"Unknown movement method: {movement_method}")
    if queue_method not in QUEUE_METHODS:
        raise ValueError(f"Unknown queue method: {queue_method}")
    sectors = L3Config.load(profile)
    roads = L4Config.load(profile)
    if capture.recording != sectors.recording or capture.recording != roads.recording:
        raise ValueError("Capture does not match the recording profile")
    tracks = present(
        capture.tracks(tracking), capture, RoadGeometry(roads), vehicle_labels
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "result"
        out.mkdir()
        capture.save(out / "capture.npz")
        frames = capture.alignment[:, 0]
        np.savetxt(
            out / "transforms.txt",
            np.column_stack((frames, capture.alignment[:, 3:])),
            delimiter=",",
            fmt=["%d"] + ["%.17g"] * 9,
        )
        tracks.to_csv(out / "tracks.csv", index=False)
        projection = project(tracks, telemetry, out, capture.recording, frames)
        source = out / "kinematics.csv"
        (out / "l3").mkdir()
        data = kinematics(source, sectors.recording)
        movement = l3.analyze(data, movement_method, sectors)
        network = l4.run(source, out / "l4", method=queue_method, config=roads)
        if network["observations"] != len(tracks) or network["frames"] != len(frames):
            raise ValueError("L4 did not receive every frame and track observation")
        l3.export(
            movement,
            source,
            out / "l3",
            observations=data,
            queues=(queue_method, out / "l4/queue_decisions.csv"),
        )
        manifest = {
            "tracking": tracking,
            "vehicle_labels": vehicle_labels,
            "movement_method": movement_method,
            "queue_method": queue_method,
            "recording": asdict(capture.recording),
            "first_frame": int(frames[0]),
            "last_frame": int(frames[-1]),
            "samples": len(frames),
            "detector": capture.provenance,
            "detections": len(capture.detections),
            "registration": {
                "min_inliers": int(capture.alignment[:, 1].min()),
                "max_median_error_px": float(capture.alignment[:, 2].max()),
            },
            "tracks": int(tracks.track_id.nunique()),
            "observations": len(tracks),
            "speed_source": "valid L2 kinematics only",
            "valid_speeds": projection["valid_kinematic_observations"],
            "movements": len(movement.crossings),
            "queue_spans": network["spans"],
            "sha256": {
                "telemetry": digest(telemetry),
                "profile": digest(profile),
                "geometry": digest(roads.geometry),
                **{
                    name: digest(out / name)
                    for name in (
                        "capture.npz",
                        "tracks.csv",
                        "transforms.txt",
                        "kinematics.csv",
                        "l3/movement_events.csv",
                        "l3/frame_metrics.csv",
                        "l3/l3_analysis.json",
                        "l4/bindings.csv",
                        "l4/queue_decisions.csv",
                    )
                },
            },
        }
        (out / "run.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
        out.rename(dest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--video", type=Path, help="Original recording for tiled acquisition"
    )
    mode.add_argument(
        "--capture", type=Path, help="Reuse a previous capture.npz without the GPU"
    )
    parser.add_argument(
        "--telemetry", type=Path, required=True, help="Full recording DJI SRT"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tracking", choices=TRACKING, default=DEFAULT_TRACKING)
    parser.add_argument(
        "--vehicle-labels", choices=LABEL_METHODS, default=DEFAULT_VEHICLE_LABELS
    )
    parser.add_argument(
        "--movement-method", choices=MOVEMENT_METHODS, default=DEFAULT_MOVEMENT
    )
    parser.add_argument("--queue-method", choices=QUEUE_METHODS, default=DEFAULT_QUEUE)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    gpu = parser.add_argument_group("video acquisition")
    gpu.add_argument("--start-frame", type=int)
    gpu.add_argument(
        "--samples", type=int, help="Number of sampled frames, required for video"
    )
    root = Path(".experiments/ednet-tensorrt-cpp")
    gpu.add_argument(
        "--engine", type=Path, default=root / "models/ednet-medium-1280-fp32.engine"
    )
    gpu.add_argument("--runtime", type=Path, default=root / "python-packages")
    gpu.add_argument("--roi", type=Path, default=Path("configs/l1_rois.json"))
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    if not args.telemetry.is_file():
        parser.error("Missing telemetry file")
    recording = L4Config.load(args.profile).recording
    if args.video:
        if args.samples is None or args.samples < 5:
            parser.error("Video requires at least 5 samples for L2 kinematics")
        capture = acquire(
            args.video,
            args.engine,
            args.runtime,
            args.roi,
            recording,
            args.start_frame or 0,
            args.samples,
        )
    else:
        if args.samples is not None or args.start_frame is not None:
            parser.error("Replay uses the entire captured window")
        capture = Capture.load(args.capture, recording)
    result = run(
        capture,
        args.telemetry,
        args.output_dir,
        args.tracking,
        args.profile,
        args.vehicle_labels,
        movement_method=args.movement_method,
        queue_method=args.queue_method,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
