from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from video_intelligence.l2 import (
    EARTH_RADIUS_M,
    ProjectionConfig,
    nearest_telemetry,
    parse_telemetry,
    project_ground_points,
    stabilize_track_points,
)


def point(value: str) -> tuple[float, float]:
    try:
        x, y = value.split(",", maxsplit=1)
        return float(x), float(y)
    except ValueError as error:
        raise argparse.ArgumentTypeError("points must use x,y pixel coordinates") from error


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure ground-plane distances between image points using DJI telemetry."
    )
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--time", type=float, required=True, help="Source video time in seconds")
    parser.add_argument("--point", type=point, action="append", required=True)
    parser.add_argument("--source-frame", type=int)
    parser.add_argument("--source-fps", type=float, default=29.97002997002997)
    parser.add_argument("--stabilization-transforms", type=Path)
    parser.add_argument("--stabilization-reference-frame", type=int)
    args = parser.parse_args()
    if len(args.point) < 2:
        parser.error("provide at least two --point x,y arguments")

    config = ProjectionConfig()
    telemetry = parse_telemetry(args.telemetry, config)
    source_frame = (
        args.source_frame
        if args.source_frame is not None
        else round(args.time * args.source_fps)
    )
    points = pd.DataFrame(
        {
            "track_id": range(1, len(args.point) + 1),
            "source_frame": source_frame,
            "time_seconds": args.time,
            "bottom_x": [value[0] for value in args.point],
            "bottom_y": [value[1] for value in args.point],
        }
    )

    fixed_pose = None
    reference_frame = None
    if args.stabilization_transforms is not None:
        reference_frame = args.stabilization_reference_frame
        if reference_frame is None:
            transforms = np.loadtxt(
                args.stabilization_transforms, delimiter=",", ndmin=2
            )
            reference_frame = int(transforms[:, 0].min()) - 1
        points, reference_frame = stabilize_track_points(
            points, args.stabilization_transforms, reference_frame
        )
        reference_time = reference_frame / args.source_fps
        fixed_pose = telemetry.iloc[
            (telemetry["time_seconds"] - reference_time).abs().argmin()
        ]

    aligned = nearest_telemetry(points, telemetry)
    projected = project_ground_points(aligned, config, fixed_pose)
    origin_latitude = math.radians(float(projected["local_origin_latitude"].iloc[0]))
    origin_longitude = math.radians(float(projected["local_origin_longitude"].iloc[0]))

    output_points = []
    for index, row in projected.iterrows():
        latitude = math.degrees(
            origin_latitude + float(row["ground_north_m_raw"]) / EARTH_RADIUS_M
        )
        longitude = math.degrees(
            origin_longitude
            + float(row["ground_east_m_raw"])
            / (EARTH_RADIUS_M * math.cos(origin_latitude))
        )
        output_points.append(
            {
                "index": index + 1,
                "pixel_x": round(float(row["bottom_x"]), 2),
                "pixel_y": round(float(row["bottom_y"]), 2),
                "east_m": round(float(row["ground_east_m_raw"]), 3),
                "north_m": round(float(row["ground_north_m_raw"]), 3),
                "latitude": round(latitude, 8),
                "longitude": round(longitude, 8),
            }
        )

    coordinates = projected[["ground_east_m_raw", "ground_north_m_raw"]].to_numpy(float)
    segment_distances = np.hypot(
        np.diff(coordinates[:, 0]), np.diff(coordinates[:, 1])
    )
    output = {
        "source_frame": source_frame,
        "time_seconds": args.time,
        "stabilization_reference_frame": reference_frame,
        "points": output_points,
        "segment_distances_m": [round(float(value), 3) for value in segment_distances],
        "total_distance_m": round(float(segment_distances.sum()), 3),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
