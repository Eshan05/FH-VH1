from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter


EARTH_RADIUS_M = 6_378_137.0


@dataclass(frozen=True)
class ProjectionConfig:
    frame_width: int = 3840
    frame_height: int = 2160
    sensor_width_35mm: float = 36.0
    minimum_downward_ray: float = 0.05
    telemetry_median_window: int = 31
    position_smoothing_window: int = 11
    stationary_threshold_kmh: float = 1.5


FIELD_PATTERNS = {
    "focal_mm": re.compile(r"\[focal_len:\s*([-+0-9.]+)\]"),
    "digital_zoom": re.compile(r"\[dzoom_ratio:\s*([-+0-9.]+)\]"),
    "latitude": re.compile(r"\[latitude:\s*([-+0-9.]+)\]"),
    "longitude": re.compile(r"\[longitude:\s*([-+0-9.]+)\]"),
    "relative_altitude_m": re.compile(r"\[rel_alt:\s*([-+0-9.]+)"),
    "gimbal_yaw_deg": re.compile(r"gb_yaw:\s*([-+0-9.]+)"),
    "gimbal_pitch_deg": re.compile(r"gb_pitch:\s*([-+0-9.]+)"),
    "gimbal_roll_deg": re.compile(r"gb_roll:\s*([-+0-9.]+)"),
}


def srt_time_seconds(value: str) -> float:
    hours, minutes, rest = value.split(":")
    seconds, milliseconds = rest.split(",")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(milliseconds) / 1000


def parse_telemetry(path: Path, config: ProjectionConfig) -> pd.DataFrame:
    rows = []
    blocks = re.split(r"\r?\n\s*\r?\n", path.read_text(encoding="utf-8", errors="replace"))
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 3 or "-->" not in lines[1]:
            continue
        metadata = " ".join(lines[2:])
        row = {"time_seconds": srt_time_seconds(lines[1].split(" --> ")[0])}
        for field, pattern in FIELD_PATTERNS.items():
            match = pattern.search(metadata)
            if match is None:
                break
            row[field] = float(match.group(1))
        else:
            rows.append(row)
    if not rows:
        raise ValueError(f"No DJI telemetry records found in {path}")

    telemetry = pd.DataFrame(rows).sort_values("time_seconds").drop_duplicates("time_seconds")
    smooth_fields = [
        "latitude",
        "longitude",
        "relative_altitude_m",
        "gimbal_yaw_deg",
        "gimbal_pitch_deg",
        "gimbal_roll_deg",
    ]
    for field in smooth_fields:
        telemetry[field] = telemetry[field].rolling(
            config.telemetry_median_window, center=True, min_periods=1
        ).median()
    return telemetry.reset_index(drop=True)


def nearest_telemetry(tracks: pd.DataFrame, telemetry: pd.DataFrame) -> pd.DataFrame:
    left = tracks.sort_values("time_seconds").copy()
    right = telemetry.sort_values("time_seconds").rename(
        columns={"time_seconds": "telemetry_time_seconds"}
    )
    merged = pd.merge_asof(
        left,
        right,
        left_on="time_seconds",
        right_on="telemetry_time_seconds",
        direction="nearest",
        tolerance=0.05,
    )
    missing = merged["telemetry_time_seconds"].isna().sum()
    if missing:
        raise ValueError(f"Could not time-align telemetry for {missing} track observations")
    return merged.sort_values(["track_id", "time_seconds"]).reset_index(drop=True)


def stabilize_track_points(
    tracks: pd.DataFrame, transforms_path: Path, reference_frame: int | None = None
) -> tuple[pd.DataFrame, int]:
    """Map track ground points into Geo-trax/Stabilo's fixed reference frame."""
    transforms = np.loadtxt(transforms_path, delimiter=",", ndmin=2)
    if transforms.shape[1] != 10:
        raise ValueError(f"Expected frame plus 3x3 homography in {transforms_path}")

    result = tracks.copy()
    reference_frame = (
        int(result["source_frame"].min()) if reference_frame is None else reference_frame
    )
    matrices = {
        int(row[0]): row[1:].reshape(3, 3)
        for row in transforms
    }
    matrices.setdefault(reference_frame, np.eye(3))

    result["bottom_x_unstabilized"] = result["bottom_x"]
    result["bottom_y_unstabilized"] = result["bottom_y"]
    result["projection_x"] = np.nan
    result["projection_y"] = np.nan
    missing_frames = []
    for frame, indices in result.groupby("source_frame").groups.items():
        matrix = matrices.get(int(frame))
        if matrix is None:
            missing_frames.append(int(frame))
            continue
        points = np.column_stack(
            (
                result.loc[indices, "bottom_x"].to_numpy(float),
                result.loc[indices, "bottom_y"].to_numpy(float),
                np.ones(len(indices)),
            )
        )
        mapped = points @ matrix.T
        result.loc[indices, "projection_x"] = mapped[:, 0] / mapped[:, 2]
        result.loc[indices, "projection_y"] = mapped[:, 1] / mapped[:, 2]

    if missing_frames:
        preview = ", ".join(map(str, missing_frames[:5]))
        raise ValueError(f"Missing stabilization transforms for source frames: {preview}")
    return result, reference_frame


def project_ground_points(
    data: pd.DataFrame,
    config: ProjectionConfig,
    fixed_pose: pd.Series | None = None,
) -> pd.DataFrame:
    result = data.copy()
    if fixed_pose is None:
        pose = result
        lat0 = math.radians(float(result["latitude"].median()))
        lon0 = math.radians(float(result["longitude"].median()))
    else:
        pose = pd.DataFrame(
            {
                field: np.full(len(result), float(fixed_pose[field]))
                for field in FIELD_PATTERNS
            }
        )
        lat0 = math.radians(float(fixed_pose["latitude"]))
        lon0 = math.radians(float(fixed_pose["longitude"]))

    latitude = np.radians(pose["latitude"].to_numpy(float))
    longitude = np.radians(pose["longitude"].to_numpy(float))
    camera_east = (longitude - lon0) * math.cos(lat0) * EARTH_RADIUS_M
    camera_north = (latitude - lat0) * EARTH_RADIUS_M
    camera_up = pose["relative_altitude_m"].to_numpy(float)

    yaw = np.radians(pose["gimbal_yaw_deg"].to_numpy(float))
    pitch_down = np.radians(-pose["gimbal_pitch_deg"].to_numpy(float))
    roll = np.radians(pose["gimbal_roll_deg"].to_numpy(float))

    forward = np.column_stack(
        [
            np.sin(yaw) * np.cos(pitch_down),
            np.cos(yaw) * np.cos(pitch_down),
            -np.sin(pitch_down),
        ]
    )
    right = np.column_stack([np.cos(yaw), -np.sin(yaw), np.zeros_like(yaw)])
    down = np.column_stack(
        [
            -np.sin(yaw) * np.sin(pitch_down),
            -np.cos(yaw) * np.sin(pitch_down),
            -np.cos(pitch_down),
        ]
    )
    rolled_right = np.cos(roll)[:, None] * right + np.sin(roll)[:, None] * down
    rolled_down = -np.sin(roll)[:, None] * right + np.cos(roll)[:, None] * down

    focal_pixels = (
        config.frame_width
        * pose["focal_mm"].to_numpy(float)
        * pose["digital_zoom"].to_numpy(float)
        / config.sensor_width_35mm
    )
    point_x = result.get("projection_x", result["bottom_x"]).to_numpy(float)
    point_y = result.get("projection_y", result["bottom_y"]).to_numpy(float)
    normalized_x = (point_x - config.frame_width / 2) / focal_pixels
    normalized_y = (point_y - config.frame_height / 2) / focal_pixels
    rays = forward + normalized_x[:, None] * rolled_right + normalized_y[:, None] * rolled_down
    valid = rays[:, 2] < -config.minimum_downward_ray
    distance = np.full(len(result), np.nan)
    distance[valid] = -camera_up[valid] / rays[valid, 2]

    result["ground_east_m_raw"] = camera_east + distance * rays[:, 0]
    result["ground_north_m_raw"] = camera_north + distance * rays[:, 1]
    result["local_origin_latitude"] = math.degrees(lat0)
    result["local_origin_longitude"] = math.degrees(lon0)
    result["projection_valid"] = valid
    return result


def odd_window(requested: int, length: int) -> int:
    window = min(requested, length if length % 2 else length - 1)
    return max(3, window)


def smooth_segment(segment: pd.DataFrame, config: ProjectionConfig) -> pd.DataFrame:
    segment = segment.sort_values("time_seconds").copy()
    if len(segment) < 5:
        segment["kinematics_valid"] = False
        for field in [
            "ground_east_m",
            "ground_north_m",
            "velocity_east_mps",
            "velocity_north_mps",
            "speed_mps",
            "speed_kmh",
            "acceleration_east_mps2",
            "acceleration_north_mps2",
            "acceleration_mps2",
        ]:
            segment[field] = np.nan
        return segment

    time = segment["time_seconds"].to_numpy(float)
    median_step = float(np.median(np.diff(time)))
    grid_time = np.arange(time[0], time[-1] + median_step * 0.25, median_step)
    east = np.interp(grid_time, time, segment["ground_east_m_raw"].to_numpy(float))
    north = np.interp(grid_time, time, segment["ground_north_m_raw"].to_numpy(float))
    east = median_filter(east, size=3, mode="nearest")
    north = median_filter(north, size=3, mode="nearest")
    window = odd_window(config.position_smoothing_window, len(grid_time))
    if window >= 5:
        east = savgol_filter(east, window, 2, mode="interp")
        north = savgol_filter(north, window, 2, mode="interp")

    velocity_east = np.gradient(east, grid_time)
    velocity_north = np.gradient(north, grid_time)
    speed = np.hypot(velocity_east, velocity_north)
    if window >= 5:
        speed = savgol_filter(speed, window, 2, mode="interp")
    acceleration_east = np.gradient(velocity_east, grid_time)
    acceleration_north = np.gradient(velocity_north, grid_time)
    signed_acceleration = np.gradient(speed, grid_time)

    segment["ground_east_m"] = np.interp(time, grid_time, east)
    segment["ground_north_m"] = np.interp(time, grid_time, north)
    segment["velocity_east_mps"] = np.interp(time, grid_time, velocity_east)
    segment["velocity_north_mps"] = np.interp(time, grid_time, velocity_north)
    segment["speed_mps"] = np.maximum(0, np.interp(time, grid_time, speed))
    segment["speed_kmh"] = segment["speed_mps"] * 3.6
    segment["acceleration_east_mps2"] = np.interp(time, grid_time, acceleration_east)
    segment["acceleration_north_mps2"] = np.interp(time, grid_time, acceleration_north)
    segment["acceleration_mps2"] = np.interp(time, grid_time, signed_acceleration)
    if "local_origin_latitude" in segment:
        origin_latitude = math.radians(float(segment["local_origin_latitude"].iloc[0]))
        origin_longitude = math.radians(float(segment["local_origin_longitude"].iloc[0]))
        segment["object_latitude"] = np.degrees(
            origin_latitude + segment["ground_north_m"] / EARTH_RADIUS_M
        )
        segment["object_longitude"] = np.degrees(
            origin_longitude
            + segment["ground_east_m"] / (EARTH_RADIUS_M * math.cos(origin_latitude))
        )

    stationary = segment["speed_kmh"] < config.stationary_threshold_kmh
    segment.loc[stationary, ["speed_mps", "speed_kmh", "acceleration_mps2"]] = 0.0
    plausible = (segment["speed_kmh"] <= 160) & (segment["acceleration_mps2"].abs() <= 15)
    segment["kinematics_valid"] = plausible
    return segment


def calculate_kinematics(data: pd.DataFrame, config: ProjectionConfig) -> pd.DataFrame:
    results = []
    for _, track in data.groupby("track_id", sort=False):
        track = track.sort_values("time_seconds").copy()
        time_gap = track["time_seconds"].diff().fillna(0)
        track["segment_id"] = (time_gap > 0.65).cumsum()
        for _, segment in track.groupby("segment_id", sort=False):
            valid_segment = segment[segment["projection_valid"]].copy()
            if valid_segment.empty:
                continue
            results.append(smooth_segment(valid_segment, config))
    if not results:
        raise ValueError("No valid projected track segments")
    return pd.concat(results, ignore_index=True).sort_values(
        ["processed_frame", "track_id"]
    )


def summarize_tracks(kinematics: pd.DataFrame) -> pd.DataFrame:
    valid = kinematics[kinematics["kinematics_valid"]].copy()
    summaries = []
    for track_id, track in valid.groupby("track_id"):
        track = track.sort_values("time_seconds")
        summaries.append(
            {
                "track_id": int(track_id),
                "class_name": track["class_name"].mode().iloc[0],
                "observations": len(track),
                "duration_seconds": round(track["time_seconds"].iloc[-1] - track["time_seconds"].iloc[0], 3),
                "distance_m": round(
                    np.hypot(
                        np.diff(track["ground_east_m"]), np.diff(track["ground_north_m"])
                    ).sum(),
                    3,
                ),
                "median_speed_kmh": round(track["speed_kmh"].median(), 2),
                "p95_speed_kmh": round(track["speed_kmh"].quantile(0.95), 2),
                "max_speed_kmh": round(track["speed_kmh"].max(), 2),
                "median_abs_acceleration_mps2": round(track["acceleration_mps2"].abs().median(), 3),
                "p95_abs_acceleration_mps2": round(track["acceleration_mps2"].abs().quantile(0.95), 3),
            }
        )
    return pd.DataFrame(summaries).sort_values(["observations", "track_id"], ascending=[False, True])


def run(args: argparse.Namespace) -> None:
    config = ProjectionConfig()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tracks = pd.read_csv(args.tracks)
    telemetry = parse_telemetry(args.telemetry, config)
    reference_frame = None
    fixed_pose = None
    if args.stabilization_transforms is not None:
        tracks, reference_frame = stabilize_track_points(
            tracks,
            args.stabilization_transforms,
            args.stabilization_reference_frame,
        )
        reference_time = float(
            tracks.loc[tracks["source_frame"] == reference_frame, "time_seconds"].median()
        )
        if math.isnan(reference_time):
            raise ValueError(f"No track observations at reference frame {reference_frame}")
        fixed_pose = telemetry.iloc[(telemetry["time_seconds"] - reference_time).abs().argmin()]
    aligned = nearest_telemetry(tracks, telemetry)
    projected = project_ground_points(aligned, config, fixed_pose)
    kinematics = calculate_kinematics(projected, config)
    summaries = summarize_tracks(kinematics)
    kinematics.to_csv(output_dir / "kinematics.csv", index=False)
    summaries.to_csv(output_dir / "kinematic_track_summaries.csv", index=False)
    metadata = {
        "method": (
            "Geo-trax Stabilo homography plus reference-pose pinhole ray-plane projection"
            if fixed_pose is not None
            else "DJI telemetry stabilized pinhole ray-plane projection"
        ),
        "assumptions": [
            "24 mm telemetry focal length is interpreted as 35 mm equivalent",
            "tracked bottom-center points lie on a locally flat road plane",
            "velocity is derived after temporal median and Savitzky-Golay smoothing",
        ],
        "config": asdict(config),
        "telemetry_records": len(telemetry),
        "track_observations": len(kinematics),
        "valid_kinematic_observations": int(kinematics["kinematics_valid"].sum()),
        "tracks_with_kinematics": len(summaries),
    }
    if args.stabilization_transforms is not None:
        metadata["stabilization"] = {
            "transforms": str(args.stabilization_transforms),
            "reference_source_frame": reference_frame,
            "reference_time_seconds": round(float(fixed_pose["time_seconds"]), 3),
        }
    (output_dir / "kinematics_summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Project L1 tracks into metric L2 kinematics.")
    parser.add_argument("tracks", type=Path)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--stabilization-transforms",
        type=Path,
        help="Optional Geo-trax/Stabilo frame-to-reference 3x3 homographies",
    )
    parser.add_argument(
        "--stabilization-reference-frame",
        type=int,
        help="Reference source frame; defaults to the first tracked frame",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
