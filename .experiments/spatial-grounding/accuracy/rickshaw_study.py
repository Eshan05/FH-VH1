"""Same-proposal replay: separate tracking coverage from displayed vehicle type."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import shared_tracking as shared
from reference import inside, offset
from shared_tracking import score

from video_intelligence import pipeline
from video_intelligence.tracking import tiled
from video_intelligence.shared.level_config import L4Config
from video_intelligence.shared.level_inputs import digest
from video_intelligence.shared.road_geometry import RoadGeometry
from video_intelligence.tracking.tracking_methods import DEFAULT_TRACKING
from video_intelligence.tracking.vehicle_labels import (
    DEFAULT_VEHICLE_LABELS,
    LABEL_METHODS,
    present,
)

MARKS = score.root / "rickshaw_marks.json"
MARKS_SHA = "503deb55436608d68cbaabc9dc6b2c16e3679f6ee5a7ec26f52648e3bafa45bf"
FRESH = score.root / "rickshaw_fresh.json"
FRESH_SHA = "bf9c5ede6459f6650ab8f6ce430d91e6094d3393a8428bfa11000a4bc6e11f25"
MIXED = score.root / "rickshaw_mixed.json"
MIXED_SHA = "89394812aef22cd70da55828897f0adaa64fee1f8ead0ecc302690ec7f1d56f7"
# Disjoint from the 154-mark tracking regression. Reset ID state per window.
WINDOWS = {
    42: ("return-check", 25),
    354: ("return-check", 25),
    2116: ("return-check", 25),
    3297: ("time-check", 31),
    7019: ("outbound-check", 25),
    7505: ("time-check", 25),
}
BOX = ["x1", "y1", "x2", "y2"]
PRED = [*BOX, "track_id", "class_id"]


def captures(base, dest, recording, cache):
    for clip in (130, 275, 322):
        path = base / "labelled" / str(clip) / "capture.npz"
        yield str(clip), "original", tiled.Capture.load(path, recording)
    for first, (name, count) in WINDOWS.items():
        path = Path(f"{first}.npz")
        if cache:
            capture = tiled.Capture.load(cache / path, recording)
        else:
            folder = score.root.parent / "junction-flow" / name
            poses = pd.read_csv(folder / "alignment.csv").set_index("source_frame")
            seq = [first + i * recording.stride for i in range(count)]
            capture = tiled.collect(
                recording,
                shared.frozen(seq, poses, recording, folder),
                {"source": f"junction-flow/{name}", "first": first},
            )
            capture.save(dest / path)
        if capture.alignment[0, 0] != first or len(capture.alignment) != count:
            raise ValueError("Wrong replay window")
        yield str(first), "review", capture
    yield "late", "review", tiled.Capture.load(base / "late-4k/capture.npz", recording)


def regions(split, frames, marks):
    if split == "original":
        for start, f, region, gt in shared.samples():
            if f in frames:
                labels = [
                    (i, k, 2 * (np.array(b) + np.tile(offset(region), 2)))
                    for i, k, b, _ in gt
                ]
                yield start, f, region, labels
    else:
        for area, r in enumerate(marks[split]["regions"]):
            for j, f in enumerate(r["frames"]):
                if f not in frames:
                    continue
                labels = []
                for i, (kind, *boxes) in enumerate(r["tracks"]):
                    if boxes[j] is None:
                        continue
                    x, y, w, h = boxes[j]
                    center = np.array(r["origin"]) + [x, y]
                    labels.append(
                        (i, kind, np.tile(center, 2) + np.array([-w, -h, w, h]) / 2)
                    )
                yield f"{r['frames'][0]}:{area}", f, r, labels


def match(table, region, labels, split):
    x, y = table.center_x, table.center_y
    if isinstance(region, str):
        dx, dy = offset(region)
        select = inside(region, x / 2 - dx, y / 2 - dy) & (table.class_id >= 2)
    else:
        x1, y1, x2, y2 = np.tile(region["origin"], 2) + region["roi"]
        select = (x >= x1) & (y >= y1) & (x < x2) & (y < y2)
        kinds = ["car", "tricycle", "van", "bus", "truck"]
        if split == "mixed":
            kinds.append("motorcycle")
        select &= table.class_name.isin(kinds)
    boxes = table.loc[select]
    truth = np.array([b for _, _, b in labels])
    pairs = dict(score.pairs(score.iou(truth, boxes[BOX].to_numpy())))
    for i, (tag, kind, _) in enumerate(labels):
        yield tag, kind, boxes.iloc[pairs[i]] if i in pairs else None
    for j in set(range(len(boxes))) - set(pairs.values()):
        yield -1, "extra", boxes.iloc[j]


def summarize(rows):
    marked = rows[rows.kind != "extra"]
    hits = marked.track.notna()
    tri = marked[marked.kind == "tricycle"]
    moto = marked[marked.kind == "motorcycle"]
    keys = ["clip", "region", "tag"]
    series = marked.groupby(keys).track.agg(list)
    repeated = [s for s in series if len(s) > 1]
    three_wheelers = [s for s in tri.groupby(keys).track.agg(list) if len(s) > 1]
    aliases = marked.groupby(["region", "track"]).tag.nunique()
    return {
        "marks": len(marked),
        "matched": int(hits.sum()),
        "extra": len(rows) - len(marked),
        "repeated": len(repeated),
        "complete_same_id": sum(
            not pd.isna(s).any() and len(set(s)) == 1 for s in repeated
        ),
        "split_ids": int((marked.groupby(["region", "tag"]).track.nunique() > 1).sum()),
        "shared_ids": int((aliases > 1).sum()),
        "tricycle_marks": len(tri),
        "tricycle_repeated": len(three_wheelers),
        "tricycle_same_id": sum(
            not pd.isna(s).any() and len(set(s)) == 1 for s in three_wheelers
        ),
        "tricycle_tracked": int(tri.track.notna().sum()),
        "tracker_tricycle": int((tri.tracker == "tricycle").sum()),
        "shown_tricycle": int((tri.display == "tricycle").sum()),
        "shown_car": int((tri.display == "car").sum()),
        "fallback_car": int(
            ((tri.reason == "ambiguous") & (tri.display == "car")).sum()
        ),
        "motorcycle_marks": len(moto),
        "motorcycle_tracked": int(moto.track.notna().sum()),
        "shown_motorcycle": int((moto.display == "motorcycle").sum()),
        "false_motorcycle": int(
            ((marked.kind != "motorcycle") & (marked.display == "motorcycle")).sum()
        ),
        "other_matched": int((hits & (marked.kind != "tricycle")).sum()),
        "false_tricycle": int(
            ((rows.kind != "tricycle") & (rows.display == "tricycle")).sum()
        ),
    }


def exported(capture, folder, args, expected):
    """Verify the end-to-end handoff, then score what the pipeline actually wrote."""
    manifest = pipeline.run(
        capture,
        args.telemetry,
        folder,
        tracking=args.export_method,
        vehicle_labels=args.vehicle_labels,
    )
    tracks = pd.read_csv(folder / "tracks.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(expected, tracks, check_exact=True, check_dtype=False)
    counts = shared.check_outputs(folder, tracks)
    projected = pd.read_csv(folder / "kinematics.csv")
    for key in (
        "detection_index",
        "detector_class_name",
        "class_name",
        "display_class",
        "display_basis",
    ):
        np.testing.assert_array_equal(projected[key], tracks[key])
    counts["capture_sha256"] = manifest["sha256"]["capture.npz"]
    return tracks, counts


def check_methods(frames, capture):
    for name in ("recover", "anchored", "sustained", "reconciled"):
        if name not in frames:
            continue
        indices = frames[name].detection_index
        boxes = capture.detections[indices, :5]
        if len(np.unique(boxes, axis=0)) != len(indices):
            raise AssertionError(f"{name} assigned a measurement twice")
        if "linked" in frames:
            previous = frames["linked"].set_index("detection_index")
            now = frames[name].set_index("detection_index")
            pd.testing.assert_frame_equal(
                previous.drop(columns="track_id"),
                now.loc[previous.index].drop(columns="track_id"),
                check_exact=True,
            )
            new = now.loc[~now.index.isin(previous.index)]
            np.testing.assert_array_equal(
                new[["source_frame", *BOX, "confidence", "class_id"]].to_numpy(),
                capture.detections[new.index],
            )
    if "sustained" in frames and "reconciled" in frames:
        a, b = [
            frames[name].set_index("detection_index").sort_index()
            for name in ("sustained", "reconciled")
        ]
        pd.testing.assert_frame_equal(
            a.drop(columns="track_id"), b.drop(columns="track_id")
        )
        return int(a.track_id.ne(b.track_id).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", type=Path, default=Path("artifacts/tracking-parity/integrated")
    )
    parser.add_argument(
        "--cache", type=Path, help="Use a previous run's short review captures"
    )
    parser.add_argument("--fresh", type=Path, help="Separate 9300-9444 capture.npz")
    parser.add_argument(
        "--mixed", type=Path, help="Mixed-traffic 4770-4914 capture.npz"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--methods", nargs="+", choices=tiled.TRACKING, default=list(tiled.TRACKING)
    )
    parser.add_argument(
        "--vehicle-labels", choices=LABEL_METHODS, default=DEFAULT_VEHICLE_LABELS
    )
    parser.add_argument(
        "--telemetry", type=Path, help="Also verify a full pipeline export per window"
    )
    parser.add_argument(
        "--export-method", choices=tiled.TRACKING, default=DEFAULT_TRACKING
    )
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("Duplicate method")
    if args.telemetry and args.export_method not in args.methods:
        parser.error("Include the exported tracking method in --methods")
    if (
        digest(MARKS) != MARKS_SHA
        or digest(FRESH) != FRESH_SHA
        or digest(MIXED) != MIXED_SHA
    ):
        raise ValueError("Review marks changed")
    marks = {
        k: json.loads(p.read_text())
        for k, p in (("review", MARKS), ("fresh", FRESH), ("mixed", MIXED))
    }
    config = L4Config.load()
    geometry = RoadGeometry(config)
    if any(config.recording.video != r["recording"] for r in marks.values()):
        raise ValueError("Wrong review recording")
    score.l1.torch.set_num_threads(2)
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=False)
    log, timings, exports, reassigned = [], [], {}, {}
    predictions = {name: {} for name in args.methods}
    windows = list(captures(args.base, dest, config.recording, args.cache))
    expected = {"original": 154, "review": 146}
    for key, path, first, count in (
        ("fresh", args.fresh, 9300, 68),
        ("mixed", args.mixed, 4770, 76),
    ):
        if path:
            current = tiled.Capture.load(path, config.recording)
            if not np.array_equal(
                current.alignment[:, 0], first + np.arange(25) * config.recording.stride
            ):
                raise ValueError(f"Wrong {key} capture")
            windows.append((str(first), key, current))
            expected[key] = count
    for clip, split, capture in windows:
        print("Window", clip, flush=True)
        tests = list(regions(split, set(capture.alignment[:, 0]), marks))
        frames = {}
        for name in args.methods:
            start = perf_counter()
            tracks = capture.tracks(name)
            frames[name] = tracks
            elapsed = perf_counter() - start
            display = present(tracks, capture, geometry, args.vehicle_labels)
            pd.testing.assert_frame_equal(tracks, display[tracks.columns])
            timings.append(
                (clip, name, len(tracks), elapsed, perf_counter() - start - elapsed)
            )
            if args.telemetry and name == args.export_method:
                display, exports[clip] = exported(capture, dest / clip, args, display)
            for region_id, f, region, labels in tests:
                table = display[display.source_frame == f]
                if split == "original":
                    predictions[name][f] = table[PRED].to_numpy()
                for tag, kind, row in match(table, region, labels, split):
                    values = (
                        (None,) * 5
                        if row is None
                        else (
                            int(row.track_id),
                            row.detector_class_name,
                            row.class_name,
                            row.display_class,
                            row.display_basis,
                        )
                    )
                    log.append((clip, split, name, region_id, f, tag, kind, *values))
        reassigned[clip] = check_methods(frames, capture)
    cols = (
        "clip split method region frame tag kind track detector tracker display reason"
    )
    data = pd.DataFrame(log, columns=cols.split())
    data.to_csv(dest / "observations.csv", index=False)
    pd.DataFrame(
        timings, columns=["clip", "method", "rows", "association_s", "presentation_s"]
    ).to_csv(dest / "times.csv", index=False)
    summaries = {}
    for name in args.methods:
        score.evaluate(predictions[name], name + "-", shared.samples, dest)
        table = data[data.method == name]
        result = {split: summarize(rows) for split, rows in table.groupby("split")}
        if {s: r["marks"] for s, r in result.items()} != expected:
            raise ValueError("Incomplete reference set")
        summaries[name] = result
    report = {
        "marks_sha256": MARKS_SHA,
        "fresh_sha256": digest(args.fresh) if args.fresh else None,
        "fresh_marks_sha256": FRESH_SHA,
        "vehicle_labels": args.vehicle_labels,
        "results": summaries,
        "mixed_marks_sha256": MIXED_SHA,
        "mixed_sha256": digest(args.mixed) if args.mixed else None,
        "export_method": args.export_method if args.telemetry else None,
        "exports": exports,
        "reassigned_observations": reassigned,
    }
    (dest / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summaries))


if __name__ == "__main__":
    main()
