"""Replay registered methods without rerunning detection or rendering video."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from video_intelligence.shared.level_config import DEFAULT_PROFILE, L3Config, L4Config
from video_intelligence.shared.level_inputs import (
    digest,
    kinematics,
    registered_frames,
    transform_path,
)
from video_intelligence.analysis.movements import MOVEMENT_METHODS, crossings
from video_intelligence.analysis.queue_methods import QUEUE_METHODS
from video_intelligence.shared.road_geometry import RoadGeometry


def score(level, rows, cases):
    """Only score explicit decisions; unlabeled detections are not negatives."""
    fields = (
        ("track_id", "origin", "destination")
        if level == "l3"
        else ("frame", "arm", "track_id")
    )
    predictions = (
        {tuple(row[k] for k in fields) for row in rows}
        if level == "l3"
        else {(row["frame"], row["arm"], i) for row in rows for i in row["ids"]}
    )
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    seen = set()
    for case in cases:
        key = tuple(case[k] for k in fields)
        if key in seen or type(case["expected"]) is not bool:
            raise ValueError("Expected unique labelled decisions")
        seen.add(key)
        positive = key in predictions
        counts[
            ("t" if positive == case["expected"] else "f") + ("p" if positive else "n")
        ] += 1
    if not seen:
        raise ValueError("Empty labels")
    return counts


def compare(
    level,
    source,
    dest,
    methods=None,
    transforms=None,
    labels=None,
    profile=DEFAULT_PROFILE,
):
    hashes = {"source": digest(source), "profile": digest(profile)}
    if labels:
        reference = json.loads(labels.read_text())
        if (
            reference["level"] != level
            or reference["source_sha256"] != hashes["source"]
        ):
            raise ValueError("Labels do not match replay")
        hashes["labels"] = digest(labels)
    registry = MOVEMENT_METHODS if level == "l3" else QUEUE_METHODS
    selected = list(registry) if not methods else methods
    if set(selected) - registry.keys() or len(set(selected)) != len(selected):
        raise ValueError(f"Choose unique methods from {list(registry)}")
    timings = {name: 0.0 for name in selected}
    rows_by_method = {name: [] for name in selected}
    if level == "l3":
        if transforms:
            raise ValueError("Transforms are only for L4 CSV inputs")
        config = L3Config.load(profile)
        data = kinematics(source, config.recording)
        frames = data.source_frame.nunique()
        for name in selected:
            start = perf_counter()
            paths = crossings(data, name, config)
            timings[name] = perf_counter() - start
            rows_by_method[name] = [asdict(c.event) for c in paths]
    else:
        config = L4Config.load(profile)
        hashes["geometry"] = digest(config.geometry)
        if source.suffix.lower() == ".csv":
            if transforms is None:
                hashes["sidecar"] = digest(source.with_name("kinematics_summary.json"))
            hashes["transforms"] = digest(
                transform_path(source, transforms, config.recording)
            )
        geometry = RoadGeometry(config)
        states = {name: registry[name].start(geometry) for name in selected}
        frames = 0
        for f, obs in registered_frames(source, transforms, config):
            frames += 1
            for name, state in states.items():
                start = perf_counter()
                groups = state.step(f, obs)
                timings[name] += perf_counter() - start
                rows_by_method[name].extend(
                    {"frame": f, "arm": arm, "ids": sorted(ids)}
                    for arm, ids in groups.items()
                )
    dest.mkdir(parents=True, exist_ok=False)
    result = {}
    for name, rows in rows_by_method.items():
        elapsed = timings[name]
        if level == "l3":
            result[name] = {"movements": len(rows)}
        else:
            last_seen = {}
            episodes = 0
            for row in rows:
                for track in row["ids"]:
                    key = (row["arm"], track)
                    if last_seen.get(key) != row["frame"] - config.recording.stride:
                        episodes += 1
                    last_seen[key] = row["frame"]
            result[name] = {
                "membership_runs": episodes,
                "repeat_runs": episodes - len(last_seen),
                "frames_with_groups": len({r["frame"] for r in rows}),
                "member_observations": sum(len(r["ids"]) for r in rows),
            }
        if labels:
            result[name]["labelled_decisions"] = score(level, rows, reference["cases"])
        timings[name] = {"seconds": elapsed, "frames_per_second": frames / elapsed}
        (dest / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (dest / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    manifest = {
        "level": level,
        "source_sha256": hashes["source"],
        "sha256": hashes,
        "scene": json.loads(profile.read_text(encoding="utf-8")),
        "frames": frames,
        "method_only": timings,
    }
    (dest / "run.json").write_text(json.dumps(manifest, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=["l3", "l4"])
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--transforms", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                args.level,
                args.source,
                args.output_dir,
                args.methods,
                args.transforms,
                args.labels,
                args.profile,
            ),
            indent=2,
        )
    )
