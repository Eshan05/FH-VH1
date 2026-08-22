from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


POINT_TAGS = {"highway", "crossing", "traffic_signals", "barrier", "public_transport"}


def feature(geometry: dict, properties: dict) -> dict:
    return {"type": "Feature", "geometry": geometry, "properties": properties}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract traffic context from an OSM map snapshot.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    nodes = {
        element["id"]: (element["lon"], element["lat"])
        for element in data["elements"]
        if element["type"] == "node"
    }

    road_features = []
    road_types: Counter[str] = Counter()
    named_roads: Counter[str] = Counter()
    lane_tags: Counter[str] = Counter()
    maxspeed_tags: Counter[str] = Counter()
    for element in data["elements"]:
        tags = element.get("tags", {})
        if element["type"] != "way" or "highway" not in tags:
            continue
        coordinates = [nodes[node_id] for node_id in element.get("nodes", []) if node_id in nodes]
        if len(coordinates) < 2:
            continue
        properties = {"osm_id": element["id"], **tags}
        road_features.append(feature({"type": "LineString", "coordinates": coordinates}, properties))
        road_types[tags["highway"]] += 1
        if tags.get("name"):
            named_roads[tags["name"]] += 1
        if tags.get("lanes"):
            lane_tags[tags["lanes"]] += 1
        if tags.get("maxspeed"):
            maxspeed_tags[tags["maxspeed"]] += 1

    point_features = []
    control_types: Counter[str] = Counter()
    for element in data["elements"]:
        tags = element.get("tags", {})
        if element["type"] != "node" or not POINT_TAGS.intersection(tags):
            continue
        properties = {"osm_id": element["id"], **tags}
        point_features.append(
            feature(
                {"type": "Point", "coordinates": [element["lon"], element["lat"]]},
                properties,
            )
        )
        if tags.get("highway"):
            control_types[tags["highway"]] += 1
        elif tags.get("public_transport"):
            control_types[f"public_transport:{tags['public_transport']}"] += 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "roads.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": road_features}, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "traffic_points.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": point_features}, indent=2),
        encoding="utf-8",
    )
    summary = {
        "source": "OpenStreetMap API 0.6 map snapshot",
        "attribution": data.get("attribution", "OpenStreetMap contributors"),
        "license": data.get("license", "https://opendatacommons.org/licenses/odbl/1-0/"),
        "bounds": data.get("bounds"),
        "element_counts": dict(Counter(element["type"] for element in data["elements"])),
        "road_way_count": len(road_features),
        "road_types": dict(road_types.most_common()),
        "named_roads": dict(named_roads.most_common()),
        "lane_tags": dict(lane_tags.most_common()),
        "maxspeed_tags": dict(maxspeed_tags.most_common()),
        "traffic_point_count": len(point_features),
        "traffic_point_types": dict(control_types.most_common()),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
