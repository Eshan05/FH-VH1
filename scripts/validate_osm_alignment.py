from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


EARTH_RADIUS_M = 6_378_137.0
VEHICLE_CLASSES = {"car", "van", "truck", "bus", "motorcycle", "tricycle"}


def local_xy(coordinates: np.ndarray, latitude: float, longitude: float) -> np.ndarray:
    return np.column_stack(
        (
            (np.radians(coordinates[:, 0]) - longitude)
            * math.cos(latitude)
            * EARTH_RADIUS_M,
            (np.radians(coordinates[:, 1]) - latitude) * EARTH_RADIUS_M,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check projected tracks against OSM roads.")
    parser.add_argument("kinematics", type=Path)
    parser.add_argument("roads", type=Path)
    parser.add_argument("--road-types", nargs="+", default=["primary", "tertiary"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    tracks = pd.read_csv(args.kinematics)
    required = {"object_latitude", "object_longitude", "class_name", "kinematics_valid"}
    missing = required.difference(tracks.columns)
    if missing:
        raise ValueError(f"Missing kinematics columns: {', '.join(sorted(missing))}")
    tracks = tracks[tracks["kinematics_valid"]].copy()
    roads = json.loads(args.roads.read_text(encoding="utf-8"))

    latitude = math.radians(float(tracks["object_latitude"].median()))
    longitude = math.radians(float(tracks["object_longitude"].median()))
    segments = []
    for road in roads["features"]:
        if road["properties"].get("highway") not in set(args.road_types):
            continue
        coordinates = np.asarray(road["geometry"]["coordinates"], dtype=float)
        points = local_xy(coordinates, latitude, longitude)
        segments.extend(zip(points[:-1], points[1:]))
    if not segments:
        raise ValueError("No matching OSM road segments")

    track_coordinates = np.column_stack(
        (tracks["object_longitude"].to_numpy(), tracks["object_latitude"].to_numpy())
    )
    points = local_xy(track_coordinates, latitude, longitude)
    minimum_distance = np.full(len(points), np.inf)
    for start, end in segments:
        vector = end - start
        fraction = np.clip(((points - start) @ vector) / (vector @ vector), 0, 1)
        projection = start + fraction[:, None] * vector
        minimum_distance = np.minimum(
            minimum_distance, np.linalg.norm(points - projection, axis=1)
        )
    tracks["osm_road_distance_m"] = minimum_distance
    vehicles = tracks[tracks["class_name"].isin(VEHICLE_CLASSES)]

    result = {
        "road_types": args.road_types,
        "road_segments": len(segments),
        "vehicle_observations": len(vehicles),
        "median_distance_m": round(float(vehicles["osm_road_distance_m"].median()), 2),
        "p90_distance_m": round(float(vehicles["osm_road_distance_m"].quantile(0.9)), 2),
        "within_15m_percent": round(
            float((vehicles["osm_road_distance_m"] <= 15).mean() * 100), 1
        ),
        "within_25m_percent": round(
            float((vehicles["osm_road_distance_m"] <= 25).mean() * 100), 1
        ),
        "interpretation": "OSM alignment check, not surveyed accuracy or speed ground truth",
    }
    rendered = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
