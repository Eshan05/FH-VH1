"""Build an offline, synchronized map and camera review from a shared run."""

import argparse
import csv
import json
import math
import shutil
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from .analysis.l4_analysis import QueueAxis
from .shared.level_config import DEFAULT_PROFILE, L4Config
from .shared.level_inputs import digest
from .shared.road_geometry import RoadGeometry

TEMPLATE = Path(__file__).resolve().parents[1] / "dashboard/l4"
ASSETS = ("model.js", "scene.js", "panels.js", "app.js", "styles.css")
EXPORTS = {
    "movements.csv": "l3/movement_events.csv",
    "time-series.csv": "l3/frame_metrics.csv",
    "sections.csv": "l4/band_metrics.csv",
    "journeys.geojson": "l4/movements.geojson",
    "queues.geojson": "l4/queues.geojson",
}


def read(path: Path):
    return json.loads(path.read_bytes())


def lines(path, geometry, role):
    """Undo RoadGeometry.ll in the same local frame as the bindings."""
    scale = geometry.radius * np.array([np.cos(np.radians(geometry.origin[1])), 1])
    for feature in read(path)["features"]:
        p, shape = feature["properties"], feature["geometry"]
        if p["role"] != role or shape["type"] != "LineString":
            raise ValueError(f"Unexpected feature in {path.name}")
        xy = np.radians(np.asarray(shape["coordinates"]) - geometry.origin) * scale
        if len(xy) < 2 or not np.isfinite(xy).all():
            raise ValueError(f"Invalid line in {path.name}")
        yield p, xy


def road_layers(geometry):
    """Compass names are geographic, not the camera-sector names in the L3 ledger."""
    core = geometry.en(geometry.core)
    arms, corridors = {}, {}
    for key, road in geometry.config.roads.items():
        incoming, outgoing = road.inbound, road.outbound
        for region in (incoming, outgoing):
            corridors[region] = geometry.en(geometry.regions[region]).round(4).tolist()
        edge = geometry.en(geometry.regions[incoming][:2]).mean(0)
        x, y = edge - core.mean(0)
        sector = round(math.atan2(y, x) * 4 / math.pi) % 8
        direction = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")[sector]
        arms[key] = {"name": direction, "inbound": incoming, "outbound": outgoing}
    if len({arm["name"] for arm in arms.values()}) != len(arms):
        for key, arm in arms.items():
            arm["name"] = key
    bands = [
        {
            "name": b.key,
            "region": b.region,
            "ring": b.ring.round(4).tolist(),
            "axis": b.axis.round(4).tolist(),
        }
        for b in geometry.bands
    ]
    return {
        "arms": arms,
        "corridors": corridors,
        "core": core.round(4).tolist(),
        "bands": bands,
    }


def movement_index(data):
    """Keep exactly the measured L3 piece, not every occurrence of its ID."""
    frames = data["frameSeries"]
    processed = {t["processedFrame"]: i for i, t in enumerate(frames)}
    selected = {}
    tracks = set()
    for event in data["events"]:
        if event["trackId"] in tracks:
            raise ValueError("Ambiguous qualifying movement ID")
        tracks.add(event["trackId"])
        event.pop("points", None)
        event["journey"] = None
        event["completion"] = processed[event["completionFrame"]]
        samples = event["samples"]
        if len(samples) != event["observations"] or not samples:
            raise ValueError("Missing movement evidence")
        previous = -1
        for sample in samples:
            i = sample["index"]
            if not previous < i < len(frames):
                raise ValueError("Invalid movement sample clock")
            previous = i
            key = (frames[i]["sourceFrame"], event["trackId"])
            if key in selected:
                raise ValueError(f"Duplicate movement sample {key}")
            selected[key] = sample
        if event["completion"] not in {s["index"] for s in samples}:
            raise ValueError("Unobserved movement completion")
    return selected


def enrich(sample, row, binding, point):
    speed = float(row["speed_kmh"])
    box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
    # Early shared runs did not yet duplicate camera boxes in the L3 handoff.
    sample.setdefault("box", [round(v, 1) for v in box])
    if (
        row["kinematics_valid"] != "True"
        or round(speed, 2) != sample["speedKmh"]
        or sample["queue"]["region"] != binding["queue"]
        or sample["display"] != row["display_class"]
        or sample["tracker"] != row["class_name"]
        or sample["detector"] != row["detector_class_name"]
        or sample["basis"] != row["display_basis"]
        or any(abs(a - v) > 0.051 for a, v in zip(box, sample["box"], strict=True))
    ):
        raise ValueError("Inconsistent movement evidence")
    ve, vn = float(row["velocity_east_mps"]), float(row["velocity_north_mps"])
    # Bearing is the direction of travel, not the orientation of the vehicle.
    heading = None
    if speed > 0 and math.hypot(ve, vn) > 0:
        heading = round(math.degrees(math.atan2(ve, vn))) % 360
    sample.update(
        point=point,
        piece=int(binding["piece"]),
        heading=heading,
        acceleration=round(float(row["acceleration_mps2"]), 2),
        confidence=round(float(row["confidence"]), 4),
        sizeProxy=round(float(row["size_proxy_m"]), 2)
        if row.get("size_proxy_m")
        else None,
        arm=binding["arm"],
        direction=binding["direction"],
        band=binding["band"],
        approach=binding["approach"],
        lon=float(binding["lon"]),
        lat=float(binding["lat"]),
    )


def join_rows(run, data, manifest):
    frames, bands = data["frameSeries"], data["map"]["bands"]
    selected = movement_index(data)
    ticks = {f["sourceFrame"]: f for f in frames}
    ids = {band["name"]: j for j, band in enumerate(bands)}
    by_band = defaultdict(list)
    tracked = defaultdict(set)
    band_speeds = defaultdict(list)
    for f in frames:
        f.update(queued=[], spans=[], bands={}, context=[])
    # The shared pipeline exports both rows in the same order. Verify the keys
    # while streaming rather than loading both complete tables into memory.
    count = 0
    with (
        (run / "kinematics.csv").open(newline="") as observations,
        (run / "l4/bindings.csv").open(newline="") as assignments,
    ):
        for row, b in zip(
            csv.DictReader(observations), csv.DictReader(assignments), strict=True
        ):
            if (row["source_frame"], row["track_id"], row["class_name"]) != (
                b["frame"],
                b["id"],
                b["kind"],
            ):
                raise ValueError("Kinematics and network rows are out of sync")
            count += 1
            key = frame, track = int(b["frame"]), int(b["id"])
            tick = ticks[frame]
            valid = row["kinematics_valid"] == "True"
            if valid != bool(b["estimated_kmh"]) or (
                valid
                and not math.isclose(float(b["estimated_kmh"]), float(row["speed_kmh"]))
            ):
                raise ValueError(f"Invalid speed binding at {key}")
            if b["band"] != "unresolved":
                band = ids[b["band"]]
                by_band[frame, band].append(b["estimated_kmh"])
                tracked[band].add(track)
                if valid:
                    band_speeds[band].append(float(b["estimated_kmh"]))
            point = [round(float(b[c]), 4) for c in ("east", "north")]
            if b["queue"]:
                tick["queued"].append(
                    {
                        "id": track,
                        "region": b["queue"],
                        "point": point,
                        "box": [
                            round(float(row[k]), 1) for k in ("x1", "y1", "x2", "y2")
                        ],
                    }
                )
            if key in selected:
                enrich(selected.pop(key), row, b, point)
            else:
                # Unqualified observations are optional, unlabelled context,
                # never additional inspectable movements.
                box = [round(float(row[k])) for k in ("x1", "y1", "x2", "y2")]
                tick["context"].append([*box, *(round(x, 2) for x in point)])
    if selected or count != manifest["observations"]:
        raise ValueError("Incomplete L1-L4 observation join")
    with (run / "l4/band_metrics.csv").open(newline="") as fp:
        metrics = {row["band"]: row for row in csv.DictReader(fp)}
    if metrics.keys() - ids.keys():
        raise ValueError("Unknown road section")
    for (f, i), values in by_band.items():
        speeds = [float(v) for v in values if v]
        ticks[f]["bands"][i] = [
            len(values),
            round(median(speeds), 2) if speeds else None,
        ]
    for i, band in enumerate(bands):
        row = metrics.get(band["name"], {})
        n = sum(t["bands"].get(i, (0,))[0] for t in frames)
        speed = row.get("median_estimated_kmh")
        if (
            n != int(row.get("samples", 0))
            or len(tracked[i]) != int(row.get("observed_ids", 0))
            or len(band_speeds[i]) != int(row.get("speed_samples", 0))
            or bool(speed) != bool(band_speeds[i])
            or speed
            and not math.isclose(float(speed), median(band_speeds[i]))
        ):
            raise ValueError(f"Inconsistent section metrics for {band['name']}")
        band.update(
            observed=len(tracked[i]), median=round(float(speed), 1) if speed else None
        )


def link_journeys(data, paths, stride):
    """Only identify a journey with a movement when the whole observed piece matches."""
    frames = data["frameSeries"]
    by_key = {
        (
            e["trackId"],
            frames[e["samples"][0]["index"]]["sourceFrame"],
            frames[e["samples"][-1]["index"]]["sourceFrame"],
        ): e
        for e in data["events"]
    }
    seen = set()
    for p, points in paths:
        key = p["id"], p["first"], p["last"]
        if key in seen or p["last"] - p["first"] != (len(points) - 1) * stride:
            raise ValueError(f"Invalid observed journey {key}")
        seen.add(key)
        event = by_key.get(key)
        if not event:
            continue
        samples = event["samples"]
        timeline = [frames[s["index"]]["sourceFrame"] for s in samples]
        if timeline != list(range(p["first"], p["last"] + 1, stride)):
            continue
        if len({s["piece"] for s in samples}) != 1 or not np.allclose(
            points, [s["point"] for s in samples], atol=0.002, rtol=0
        ):
            raise ValueError(f"Inconsistent mapped path {key}")
        directions = [
            (s["arm"], s["direction"]) for s in samples if s["direction"] != "unknown"
        ]
        if (
            not directions
            or directions[0] != (p["source"], "in")
            or directions[-1] != (p["target"], "out")
        ):
            raise ValueError(f"Inconsistent journey direction {key}")
        event["journey"] = {"origin": p["source"], "destination": p["target"]}
    return len(seen)


def evidence(run: Path, profile=DEFAULT_PROFILE):
    config = L4Config.load(profile)
    geometry = RoadGeometry(config)
    manifest = read(run / "run.json")
    if manifest["recording"] != asdict(config.recording):
        raise ValueError("Wrong recording profile")
    for name in (
        "profile",
        "geometry",
        "kinematics.csv",
        "transforms.txt",
        "l3/l3_analysis.json",
        "l3/movement_events.csv",
        "l3/frame_metrics.csv",
        "l4/bindings.csv",
        "l4/queue_decisions.csv",
    ):
        path = {"profile": profile, "geometry": config.geometry}.get(name, run / name)
        if digest(path) != manifest["sha256"][name]:
            raise ValueError(f"Stale analysis input: {name}")
    data = read(run / "l3/l3_analysis.json")["data"]
    frames = data["frameSeries"]
    ticks = {f["sourceFrame"]: f for f in frames}
    expected = range(
        manifest["first_frame"], manifest["last_frame"] + 1, config.recording.stride
    )
    if (
        list(ticks) != list(expected)
        or len(frames) != len(expected)
        or len(frames) != manifest["samples"]
        or len(data["events"]) != manifest["movements"]
        or any(
            abs(
                f["sourceTime"]
                - f["sourceFrame"]
                / config.recording.nominal_fps
                * config.recording.seconds_per_nominal_second
            )
            > 0.00051
            for f in frames
        )
    ):
        raise ValueError("Inconsistent event or sample clock")
    data["map"] = road_layers(geometry)
    join_rows(run, data, manifest)
    folder = run / "l4"
    journeys = link_journeys(
        data,
        lines(folder / "movements.geojson", geometry, "observed_desire_line"),
        config.recording.stride,
    )
    axes = {
        region: QueueAxis(geometry.queue_axis(region)) for region in geometry.regions
    }
    for p, coords in lines(folder / "queues.geojson", geometry, "observed_center_span"):
        tick = ticks[p["frame"]]
        members = {
            q["id"]: q["point"] for q in tick["queued"] if q["region"] == p["arm"]
        }
        length = np.linalg.norm(np.diff(coords, axis=0), axis=1).sum()
        axis = axes[p["arm"]]
        if (
            not set(p["ids"]) <= members.keys()
            or len(set(p["ids"])) < 2
            or len(set(p["ids"])) != len(p["ids"])
            or abs(length - p["estimated_m"]) > 0.01
            or any(
                np.linalg.norm(axis.at(axis.station(members[p["ids"][i]])) - coords[i])
                > 0.002
                for i in (0, -1)
            )
        ):
            raise ValueError(f"Unmatched queue span at {p['frame']}")
        tick["spans"].append(
            {
                "region": p["arm"],
                "members": p["ids"],
                "length": p["estimated_m"],
                "points": coords.round(4).tolist(),
            }
        )
    summary = read(folder / "l4_summary.json")
    if (
        journeys != summary["journeys"]
        or not sum(len(t["spans"]) for t in frames)
        == summary["spans"]
        == manifest["queue_spans"]
        or sum(n for t in frames for n, _ in t["bands"].values()) != summary["assigned"]
    ):
        raise ValueError("Inconsistent L4 exports")
    data["meta"].update(
        replay=True,
        tracking=manifest["tracking"],
        vehicleLabels=manifest["vehicle_labels"],
        mappedCount=sum(e["journey"] is not None for e in data["events"]),
        networkCount=journeys,
    )
    return data


def write_assets(out):
    for name in ASSETS:
        shutil.copyfile(TEMPLATE / name, out / name)
    html = (TEMPLATE / "index.html").read_text(encoding="utf8")
    icons = (TEMPLATE / "icons.svg").read_text(encoding="utf8")
    (out / "index.html").write_text(html.replace("@@ICONS@@", icons), encoding="utf8")


def write_exports(out, run):
    for name, source in EXPORTS.items():
        shutil.copyfile(run / source, out / name)


def write_data(out, data):
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    (out / "data.js").write_text(
        "window.PULSE_DATA=" + payload + ";\n", encoding="utf8"
    )


def build(run, dest, *, video=None, frames=None, hashes=None, profile=DEFAULT_PROFILE):
    from .replay.replay_media import encode

    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    if (video is None) == (frames is None) or (frames is not None) != (
        hashes is not None
    ):
        raise ValueError("Provide --video or both --frames and --frame-hashes")
    data = evidence(run, profile)
    source_hash = digest(video or hashes)
    if video is not None and profile.resolve() == DEFAULT_PROFILE.resolve():
        expected = read(TEMPLATE.parents[1] / "configs/raw_intersection.json")["video"]
        if source_hash != expected:
            raise ValueError("Wrong source video for the Intersection profile")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "replay"
        out.mkdir()
        write_assets(out)
        write_exports(out, run)
        encode(
            run, data, L4Config.load(profile), out / "replay.mp4", video, frames, hashes
        )
        write_data(out, data)
        report = {
            "input": digest(run / "run.json"),
            "frames": len(data["frameSeries"]),
            "movements": len(data["events"]),
            "mapped": data["meta"]["mappedCount"],
            "observations": sum(len(t["samples"]) for t in data["events"]),
            "maxReprojectionPx": data["meta"]["maxReprojectionPx"],
            "colourVotes": sum("colour" in t for t in data["events"]),
            "source": {"video" if video is not None else "frameIndex": source_hash},
            "sha256": {
                p.relative_to(out).as_posix(): digest(p)
                for p in sorted(out.rglob("*"))
                if p.is_file()
            },
        }
        (out / "manifest.json").write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
        out.rename(dest)
    return report


def main():
    import cv2

    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Shared pipeline analysis directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Original full recording")
    source.add_argument(
        "--frames", type=Path, help="Verified clean camera JPEG directory"
    )
    parser.add_argument(
        "--frame-hashes", type=Path, help="SHA-256 index, by source frame"
    )
    args = parser.parse_args()
    report = build(
        args.run,
        args.output_dir,
        video=args.video,
        frames=args.frames,
        hashes=args.frame_hashes,
        profile=args.profile,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "sha256"}, indent=2))


if __name__ == "__main__":
    main()
