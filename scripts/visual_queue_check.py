"""Score frozen image-space decisions, independently of tracker numbering."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from video_intelligence.shared.level_config import DEFAULT_PROFILE, L4Config
from video_intelligence.shared.level_inputs import digest, registered_frames, transform_path
from video_intelligence.analysis.queue_methods import QUEUE_METHODS, explain
from video_intelligence.shared.road_geometry import RoadGeometry


def match(points, obs, radius):
    if not obs:
        return {}
    distance = cdist(points, [r[2:] for r in obs])
    # Maximize valid one-to-one matches before minimizing total distance.
    a, b = linear_sum_assignment(
        np.where(distance <= radius, distance, (len(points) + 1) * radius)
    )
    return {
        int(i): obs[j][0] for i, j in zip(a, b, strict=True) if distance[i, j] <= radius
    }


def check(source, labels, dest, images, profile=DEFAULT_PROFILE, windows=()):
    spec = json.loads(labels.read_text())
    config = L4Config.load(profile)
    geometry = RoadGeometry(config)
    wanted = {sample["frame"] for sample in spec["frames"]}
    frames = {}
    predictions = {name: {} for name in QUEUE_METHODS}
    reasons = {}
    hashes = []
    for path in (source, *windows):
        # Windows have independent ID namespaces and must warm up separately.
        states = {
            name: method.start(geometry) for name, method in QUEUE_METHODS.items()
        }
        inputs = {"source": digest(path)}
        if path.suffix.lower() == ".csv":
            inputs["sidecar"] = digest(path.with_name("kinematics_summary.json"))
            inputs["transforms"] = digest(transform_path(path, None, config.recording))
        hashes.append(inputs)
        for f, obs in registered_frames(path, config=config):
            if f in frames:
                raise ValueError(f"Labelled frame {f} appears in two windows")
            for name, state in states.items():
                groups = state.step(f, obs)
                if f in wanted:
                    predictions[name][f] = groups
                    for row in obs:
                        reasons[f, row.track_id, name] = explain(
                            state, row.track_id
                        )._asdict()
            if f in wanted:
                frames[f] = obs
    if wanted - frames.keys():
        raise ValueError("Labelled frame missing from input")
    counts = {name: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for name in predictions}
    dest.mkdir(parents=True, exist_ok=False)
    decisions = []
    clips = []
    for sample in spec["frames"]:
        f = sample["frame"]
        points = sample["positive"] + sample["negative"]
        ids = match(points, frames[f], spec["radius_px"])
        for i, xy in enumerate(points):
            truth = i < len(sample["positive"])
            row = {"frame": f, "xy": xy, "expected": truth, "id": ids.get(i)}
            row["reasons"] = (
                {name: reasons[f, ids[i], name] for name in predictions}
                if i in ids
                else None
            )
            for name, groups in predictions.items():
                hit = any(
                    ids.get(i) in members for members in groups.get(f, {}).values()
                )
                row[name] = hit
                counts[name][
                    ("t" if hit == truth else "f") + ("p" if hit else "n")
                ] += 1
            decisions.append(row)
        if images:
            offset = 2 * config.recording.nominal_fps
            pair = [cv2.imread(str(images / f"{j}.jpg")) for j in (f - offset, f)]
            if any(im is None for im in pair):
                raise ValueError(f"Missing review images at {f}")
            for row in decisions:
                if row["frame"] != f:
                    continue
                p = tuple(row["xy"])
                cv2.circle(
                    pair[1],
                    p,
                    13,
                    (0, 220, 70) if row["expected"] else (255, 190, 20),
                    2,
                )
                if row["continuity"] != row["expected"]:
                    cv2.drawMarker(
                        pair[1], p, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 3
                    )
            clips.append((f, pair))
            if not cv2.imwrite(str(dest / f"{f}.jpg"), np.vstack(pair)):
                raise OSError(f)
    if clips:
        height, width = clips[0][1][0].shape[:2]
        writer = cv2.VideoWriter(
            str(dest / "review.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            5,
            (width, height + 60),
        )
        if not writer.isOpened():
            raise OSError("Video writer unavailable")
        try:
            for f, pair in clips:
                for j, image in enumerate(pair):
                    frame = cv2.copyMakeBorder(image, 0, 60, 0, 0, cv2.BORDER_CONSTANT)
                    label = (
                        "Two seconds earlier"
                        if not j
                        else "Green: queued   Blue: negative   Red X: continuity error"
                    )
                    cv2.putText(
                        frame,
                        f"Frame {f - offset + offset * j}    {label}",
                        (20, height + 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.79,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    for _ in range(15 if j else 6):
                        writer.write(frame)
        finally:
            writer.release()
    result = {
        "source": hashes[0]["source"],
        "windows": hashes,
        "labels": digest(labels),
        "profile": digest(profile),
        "geometry": digest(config.geometry),
        "unmatched": sum(d["id"] is None for d in decisions),
        "counts": counts,
    }
    (dest / "decisions.json").write_text(json.dumps(decisions, indent=2))
    (dest / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--window",
        type=Path,
        action="append",
        default=[],
        help="Additional independently tracked clip (repeatable)",
    )
    parser.add_argument(
        "--labels", type=Path, default=Path("configs/l4_visual_review.json")
    )
    parser.add_argument("--images", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    args = parser.parse_args()
    check(
        args.source,
        args.labels,
        args.output_dir,
        args.images,
        args.profile,
        args.window,
    )
