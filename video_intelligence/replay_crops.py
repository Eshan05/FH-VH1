"""Optional L2 colour evidence from the original recording, never a resized replay."""

from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import pandas as pd

from scripts.classify_track_colors import classify
from scripts.extract_track_crops import COLOR_ELIGIBLE_CLASSES, padded_crop, select_rows


def crop_plan(data):
    """Reuse the L2 selection rules on the qualifying portion of each track."""
    candidates = []
    for trip in data["events"]:
        if trip["className"] not in COLOR_ELIGIBLE_CLASSES:
            continue
        for s in trip["samples"]:
            if s["tracker"] not in COLOR_ELIGIBLE_CLASSES:
                continue
            x1, y1, x2, y2 = s["box"]
            candidates.append(
                {
                    "source_frame": data["frameSeries"][s["index"]]["sourceFrame"],
                    "track_id": trip["trackId"],
                    "class_name": s["tracker"],
                    "confidence": s["confidence"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
    plan = defaultdict(list)
    rows = pd.DataFrame(candidates)
    if not rows.empty and rows.groupby("track_id").size().max() >= 8:
        selected = select_rows(rows, len(data["events"]), 3, 8, 30)
        for _, row in selected.iterrows():
            plan[row.source_frame].append(row)
    return plan


def record_crop(out, image, row):
    """Keep the three source crops instead of resampling them from the movie."""
    crop, (left, top, _, _) = padded_crop(image, row, 0.2)
    track_id, frame = int(row.track_id), int(row.source_frame)
    path = out / f"{track_id}-{frame}.jpg"
    if not cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(f"Could not save crop {path}")
    return {
        "track_id": track_id,
        "source_frame": frame,
        "class_name": row.class_name,
        "raw_path": str(path),
        "upscaled_path": str(path),
        "confidence": row.confidence,
        "object_width": row.width,
        "object_height": row.height,
        "object_x1": row.x1,
        "object_x2": row.x2,
        "object_y1": row.y1,
        "object_y2": row.y2,
        "crop_x1": left,
        "crop_y1": top,
    }


def attach_colours(out, data, records):
    if not records:
        return
    # The existing L2 classifier consumes a CSV of paths. Only publish the
    # portable crop names and votes, not a scratch CSV with machine-local paths.
    with TemporaryDirectory(dir=out) as work:
        folder = Path(work)
        index = folder / "crop_index.csv"
        pd.DataFrame(records).to_csv(index, index=False)
        classify(Namespace(crop_index=index, output_dir=folder))
        votes = pd.read_csv(folder / "crop_colors.csv")
        attrs = pd.read_csv(folder / "track_attributes.csv").set_index("track_id")
    index_for = {f["sourceFrame"]: i for i, f in enumerate(data["frameSeries"])}
    for trip in data["events"]:
        track = trip["trackId"]
        if track not in attrs.index:
            continue
        chosen = votes[votes.track_id == track]
        trip["colour"] = {
            "vote": attrs.at[track, "color"],
            "crops": [
                {
                    "index": index_for[r.source_frame],
                    "colour": r.color,
                    "file": "crops/" + Path(r.evidence_crop).name,
                }
                for r in chosen.itertuples()
            ],
        }


def with_crops(source, data, out):
    """Tap native frames as they pass the encoder: no second video decode."""
    plan = crop_plan(data)
    crops = out / "crops"
    if plan:
        crops.mkdir()
    records = []
    for tick, image in zip(data["frameSeries"], source, strict=True):
        for row in plan.get(tick["sourceFrame"], ()):
            records.append(record_crop(crops, image, row))
        yield image
    attach_colours(out, data, records)
