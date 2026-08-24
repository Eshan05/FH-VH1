"""Replay the frozen detector output through the shared pipeline, then score exports."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import score
from approach_views import S, T, transform
from extension import extra
from reference import picks, sets

from video_intelligence import pipeline
from video_intelligence.tracking import tiled
from video_intelligence.shared.level_config import L4Config
from video_intelligence.shared.level_inputs import digest


def samples():
    # Keep the calibration overlap out of both paths.
    return (s for s in picks({**sets, **extra}) if s[0] != 5700)


def frozen(sequence, alignment, recording, folder=score.run):
    # This configuration of FastTrack uses boxes, not pixels. Check every
    # resulting ID and centre against the original real-image run below.
    image = np.zeros((recording.height, recording.width, 3), dtype=np.uint8)
    for f in sequence:
        boxes = np.load(folder / f"{f}.npy", allow_pickle=False)
        d = score.l1.DetectionSet(
            boxes[:, :4].astype("float32"),
            boxes[:, 4].astype("float32"),
            boxes[:, 5].astype("int32"),
        )
        a = alignment.loc[f].to_numpy()
        yield f, image, d, a[2:].reshape(3, 3), int(a[0]), a[1]


def check_reference(capture, clip, native, linked):
    keys = ["source_frame", "track_id"]
    original = pd.read_csv(score.run / "tracks.csv")
    saved = original.loc[original["clip"] == clip].set_index(keys).sort_index()
    now = native.set_index(keys).sort_index()
    pd.testing.assert_index_equal(now.index, saved.index, check_exact=True)
    np.testing.assert_array_equal(now.class_name, saved.class_name)
    np.testing.assert_allclose(
        now[["center_x", "center_y"]], saved[["x", "y"]], atol=0.01
    )

    # Compare the entire partition, not just the annotated frames. Translate the
    # experiment's fixed rider namespace only here, never in the pipeline.
    previous = pd.read_csv(score.run / f"input-{clip}.csv")
    riders = previous.class_name == "motorcycle"
    previous.loc[riders, "track_id"] += native.track_id.max() - 10000
    saved = previous.set_index(keys).sort_index()
    # The pilot did not enforce proposal ownership across classes. Compare
    # detector boxes (not Kalman-filtered centres or an IoU threshold).
    box = ["source_frame", "x1", "y1", "x2", "y2"]
    picked = linked.loc[linked.class_name == "motorcycle", box].to_numpy()
    motorcycle = capture.names.index("motorcycle")
    raw = capture.detections
    rider_boxes = {tuple(x) for x in raw[raw[:, 6] == motorcycle, :5]}
    if len(picked) != riders.sum() or not all(tuple(x) in rider_boxes for x in picked):
        raise ValueError("Missing or synthetic linked observation")
    rows = capture.native[capture.native[:, 6] != motorcycle]
    now = linked.set_index(keys).sort_index()
    kept = np.array([(r[0], r[7]) in now.index for r in rows])
    boxes = raw[rows[:, 8].astype(int), :5]
    before = {tuple(x) for x in np.vstack([picked, boxes])}
    after = np.vstack([picked, boxes[kept]])
    if len(after) != len(before) or {tuple(x) for x in after} != before:
        raise ValueError("A source box was lost or assigned multiple IDs")
    if not kept.all():
        saved = saved.drop(index=[(int(r[0]), int(r[7])) for r in rows[~kept]])
    pd.testing.assert_index_equal(now.index, saved.index, check_exact=True)
    np.testing.assert_array_equal(now.class_name, saved.class_name)
    for row in capture.alignment:
        f = int(row[0])
        xy = now.loc[f, ["center_x", "center_y"]].to_numpy()
        mapped = transform(S @ T @ row[3:].reshape(3, 3), xy)
        np.testing.assert_allclose(mapped, saved.loc[f, ["x", "y"]], atol=0.01)
    return int((~kept).sum())


def check_outputs(folder, tracks):
    keys = ["source_frame", "track_id"]
    kin = pd.read_csv(folder / "kinematics.csv").set_index(keys)
    network = pd.read_csv(folder / "l4/bindings.csv").set_index(["frame", "id"])
    pd.testing.assert_index_equal(tracks.set_index(keys).index, kin.index)
    pd.testing.assert_index_equal(kin.index, network.index, check_names=False)
    np.testing.assert_array_equal(network.kind, kin.class_name)
    np.testing.assert_allclose(
        network.estimated_kmh,
        kin.speed_kmh.where(kin.kinematics_valid),
        equal_nan=True,
        rtol=1e-12,
    )
    valid = kin[kin.kinematics_valid].reset_index()
    metrics = pd.read_csv(folder / "l3/frame_metrics.csv")
    ledger = pd.read_csv(folder / "l3/movement_events.csv")
    np.testing.assert_array_equal(metrics.source_frame, valid.source_frame.unique())
    if not set(ledger.track_id) <= set(valid.track_id):
        raise ValueError("An L3 movement has no valid L2 track")
    return {
        "observations": len(tracks),
        "valid_speeds": len(valid),
        "l3_events": len(ledger),
        "queued_samples": int(network.queue.notna().sum()),
    }


def coverage(predictions):
    """Class-agnostic one-to-one matches at the marked points, by reference class."""
    identities = defaultdict(list)
    classes = defaultdict(Counter)
    for start, f, region, labels in samples():
        boxes = score.cut(predictions[f], region)
        truth = np.array([label[2] for label in labels])
        pairs = dict(score.pairs(score.iou(truth, boxes[:, :4])))
        for i, (tag, kind, _, _) in enumerate(labels):
            match = int(boxes[pairs[i], 4]) if i in pairs else None
            identities[start, tag].append(match)
            classes[kind]["marked"] += 1
            classes[kind]["matched"] += int(match is not None)
    repeated = [ids for ids in identities.values() if len(ids) >= 2]
    return {
        "classes": classes,
        "repeated_ids": len(repeated),
        "same_id_all_marks": sum(
            None not in ids and len(set(ids)) == 1 for ids in repeated
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, required=True)
    args = parser.parse_args()
    score.l1.torch.set_num_threads(2)
    cv2.setNumThreads(2)
    dest = args.output_dir
    if (
        digest(score.root / "extension.py")
        != "810f01655c7cbfc40408083d6b5142d2ba18ac12268b7a94fd978cad8929a659"
    ):
        raise ValueError("Expanded labels have changed")
    wanted = {f for _, f, _, _ in samples()}
    if len(wanted) != 25 or sum(len(gt) for *_, gt in samples()) != 154:
        raise ValueError("Unexpected score set")
    dest.mkdir(parents=True, exist_ok=False)
    recording = L4Config.load().recording
    alignment = pd.read_csv(score.run / "alignment.csv").set_index("source_frame")
    predictions = {"linked": {}, "fasttrack": {}}
    report = {}
    for clip, seq in score.clips.items():
        if not wanted.intersection(seq):
            continue
        folder = dest / str(clip)
        capture = tiled.collect(
            recording,
            frozen(seq, alignment, recording),
            {"source": "accuracy/run", "clip": clip},
        )
        pipeline.run(
            capture, args.telemetry, folder, tracking="linked", vehicle_labels="tracker"
        )
        linked = pd.read_csv(folder / "tracks.csv", float_precision="round_trip")
        native = capture.tracks("fasttrack")
        conflicts = check_reference(capture, clip, native, linked)
        report[clip] = check_outputs(folder, linked)
        report[clip]["reused_proposals_avoided"] = conflicts
        print(clip, report[clip], flush=True)
        for name, table in (("linked", linked), ("fasttrack", native)):
            for f, group in table.groupby("source_frame"):
                if f in wanted:
                    predictions[name][f] = group[
                        ["x1", "y1", "x2", "y2", "track_id", "class_id"]
                    ].to_numpy()
    for name, boxes in predictions.items():
        score.evaluate(boxes, name + "-", samples, dest)
        table = pd.read_csv(dest / f"{name}-tracking.csv", index_col="start")
        ref = "l4-tracking.csv" if name == "linked" else "tracking.csv"
        before = pd.read_csv(score.root / "expanded" / ref, index_col="start")
        np.testing.assert_allclose(
            table.iloc[:-1], before.loc[table.index[:-1]], atol=1e-10
        )
        report[name] = {**table.loc["new"].to_dict(), **coverage(boxes)}
    (dest / "parity.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
