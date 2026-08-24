"""Presentation policies, independent of association, motion and queue decisions."""

import numpy as np
import pandas as pd

from ..shared.road_geometry import RoadGeometry
from .tiled import Capture
from .tracking_methods import HIGH, LIGHT

DEFAULT_VEHICLE_LABELS = "compact"


def tracker(tracks, capture, geometry):
    return pd.DataFrame(
        {"display_class": tracks.class_name, "display_basis": "tracker"}
    )


def _measure(capture, geometry, boxes):
    """Ground center and depth-normalized box diagonal, NOT 3-D vehicle length."""
    frames = np.searchsorted(capture.alignment[:, 0], boxes[:, 0])
    scale = capture.recording.scale
    h = geometry.geo @ np.diag([1 / scale, 1 / scale, 1])
    h = (h @ capture.alignment[:, 3:].reshape(-1, 3, 3))[frames]
    xy = (boxes[:, 1:3] + boxes[:, 3:5]) / 2
    ray = (h[:, :, :2] @ xy[:, :, None])[:, :, 0] + h[:, :, 2]
    if (np.abs(ray[:, 2]) < 1e-9).any():
        raise ValueError("Cannot measure a box at the projection horizon")
    ground = ray[:, :2] / ray[:, 2:]
    # Differential of the homography at the box center. Use the less
    # foreshortened axis, not the inflated range along the ground ray.
    jac = (h[:, :2, :2] - ground[:, :, None] * h[:, 2:, :2]) / ray[:, 2:, None]
    meters_per_px = np.linalg.svd(jac, compute_uv=False)[:, -1]
    return ground, meters_per_px * np.linalg.norm(boxes[:, 3:5] - boxes[:, 1:3], axis=1)


def compact(tracks: pd.DataFrame, capture: Capture, geometry: RoadGeometry):
    """Resolve car/van/rickshaw ambiguity once per track, not once per frame."""
    out = tracker(tracks, capture, geometry)
    if "tricycle" not in capture.names:
        return out
    other = tracks.loc[~tracks.class_name.isin(LIGHT), "track_id"]
    light = ~tracks.track_id.isin(other)
    selected = tracks[light]
    if selected.empty:
        return out
    raw = capture.detections
    source = selected.detection_index.to_numpy()
    boxes = raw[source]
    ground, size = _measure(capture, geometry, boxes)
    r = capture.recording
    clean = (boxes[:, 1:3] > 0).all(1) & (boxes[:, 3:5] < [r.width, r.height]).all(1)
    # Include alternate detector scores for the exact same proposal. Looking
    # only at the winning class discards useful car/tricycle disagreements.
    tri = capture.names.index("tricycle")
    _, key = np.unique(raw[:, :5], axis=0, return_inverse=True)
    scores = np.zeros((key.max() + 1, 2))
    family = [i for i, name in enumerate(capture.names) if name in LIGHT]
    relevant = np.isin(raw[:, 6], family)
    np.maximum.at(
        scores,
        (key[relevant], (raw[relevant, 6] == tri).astype(int)),
        raw[relevant, 5],
    )
    rivals, votes = scores[key[source]].T
    voted_three_wheeler = selected.class_name.eq("tricycle").to_numpy()
    out.loc[light, "size_proxy_m"] = size
    for group in selected.groupby("track_id", sort=False).indices.values():
        idx = group[clean[group]]
        support = votes[group]
        if len(idx):
            low, median, high = np.percentile(size[idx], [25, 50, 75])
            travel = np.linalg.norm(ground[idx[-1]] - ground[idx[0]])
        else:
            low = median = high = travel = np.nan
        direct = np.count_nonzero((support >= HIGH) & (rivals[group] < HIGH))
        supported = len(idx) >= 5 and np.count_nonzero(boxes[idx, 5] >= HIGH) >= 2
        # A moving scooter can receive only car/tricycle scores. Exclude
        # stationary clutter and require the entire IQR below the light band.
        if (
            supported
            and "motorcycle" in capture.names
            and 1.6 <= low
            and high <= 2.5
            and travel >= median
        ):
            label, basis = "motorcycle", "narrow"
        elif (
            supported
            and low >= 2.8
            and high <= 3.8
            and (travel >= median or direct >= 2)
        ):
            label, basis = "tricycle", "compact"
        elif (
            direct >= 2
            and direct > len(group) / 2
            and (not len(idx) or 2.8 <= median <= 4.1)
        ):
            label, basis = "tricycle", "detector"
        elif support.any() or voted_three_wheeler[group].any() or 2.8 <= median <= 4.1:
            label, basis = "car", "ambiguous"
        else:
            continue
        out.loc[selected.index[group], ["display_class", "display_basis"]] = (
            label,
            basis,
        )
    return out


LABEL_METHODS = {"tracker": tracker, "compact": compact}


def present(tracks, capture, geometry, method):
    """Attach presentation columns without overwriting the track evidence."""
    if method not in LABEL_METHODS:
        raise ValueError(f"Unknown vehicle label method: {method}")
    labels = LABEL_METHODS[method](tracks, capture, geometry)
    required = ["display_class", "display_basis"]
    if (
        not labels.index.equals(tracks.index)
        or not set(required).issubset(labels)
        or labels[required].isna().any().any()
    ):
        raise ValueError("Expected a display label for every observation")
    return pd.concat([tracks, labels], axis=1, verify_integrity=True)
