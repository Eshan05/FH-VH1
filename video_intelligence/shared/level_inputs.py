"""Validated inputs for analysis, replays and comparisons."""

import hashlib
import json
from collections.abc import Iterator
from math import isfinite
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from .level_config import L4Config, Recording


class Observation(NamedTuple):
    track_id: int
    kind: str
    x: float
    y: float


class Frame(NamedTuple):
    number: int
    observations: list[Observation]


class RegisteredSample(NamedTuple):
    frame: Frame
    # None = no L2 input. An empty dict means L2 rejected all speeds this tick.
    speeds: dict[int, float] | None = None


def digest(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def validate_observations(data: pd.DataFrame, columns: list[str]):
    keys = ["source_frame", "track_id"]
    required = set(keys + columns + ["class_name"])
    if missing := required - set(data.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if data.empty or data.duplicated(keys).any():
        raise ValueError("Empty input or duplicate track in a frame")
    if (
        not np.isfinite(data[keys + columns].to_numpy(float)).all()
        or (data[keys] % 1 != 0).any().any()
        or data.class_name.isna().any()
    ):
        raise ValueError("Invalid observation")


def kinematics(source: Path, recording: Recording | None = None) -> pd.DataFrame:
    # Keep the L2 projection and telemetry columns out of the offline working set.
    used = {
        "source_frame",
        "track_id",
        "class_name",
        "detector_class_name",
        "display_class",
        "display_basis",
        "video",
        "processed_frame",
        "time_seconds",
        "bottom_x",
        "bottom_y",
        "segment_id",
        "kinematics_valid",
        "speed_kmh",
        "bottom_x_unstabilized",
        "x1",
        "x2",
        "y1",
        "y2",
    }
    data = pd.read_csv(source, usecols=used.__contains__)
    if not {"kinematics_valid", "speed_kmh"} <= set(data):
        raise ValueError("Expected L2 validity and speed columns")
    validate_observations(
        data, ["processed_frame", "time_seconds", "bottom_x", "bottom_y"]
    )
    if recording and "video" in data and not data.video.eq(recording.video).all():
        raise ValueError("Wrong video for sector calibration")
    if data.kinematics_valid.dtype != bool:
        raise ValueError("Expected boolean kinematics_valid")
    valid = data.loc[data.kinematics_valid].copy()
    if valid.empty or not np.isfinite(valid.speed_kmh).all():
        raise ValueError("Expected valid kinematics with finite speed")
    stamps = (
        valid[["source_frame", "processed_frame", "time_seconds"]]
        .drop_duplicates()
        .sort_values("source_frame")
    )
    if (
        stamps.source_frame.duplicated().any()
        or (stamps.processed_frame % 1 != 0).any()
        or (stamps[["processed_frame", "time_seconds"]].diff() <= 0).any().any()
    ):
        raise ValueError("Expected consistent, increasing frame timestamps")
    return valid


def _registration(source: Path, transforms: Path | None, recording: Recording):
    if transforms is not None:
        return transforms, None
    meta = json.loads(source.with_name("kinematics_summary.json").read_text())
    stab = meta.get("stabilization", {})
    if (
        stab.get("reference_source_frame") != recording.reference
        or meta["config"]["frame_width"] != recording.width
        or meta["config"]["frame_height"] != recording.height
    ):
        raise ValueError("Incompatible L2 calibration")
    path = Path(stab["transforms"])
    if stab.get("transforms_relative_to") == "summary":
        path = source.parent / path
    window = stab.get("sample_window")
    if window is not None:
        first, last = window
        if (
            type(first) is not int
            or type(last) is not int
            or not 0 <= first <= last < recording.frames
            or (last - first) % recording.stride
        ):
            raise ValueError("Invalid sample window")
    return path, window


def transform_path(source: Path, transforms: Path | None, recording: Recording) -> Path:
    return _registration(source, transforms, recording)[0]


def _csv_frames(
    source: Path, transforms: Path | None, recording: Recording
) -> Iterator[RegisteredSample]:
    from ..l2 import stabilize_track_points

    transforms, window = _registration(source, transforms, recording)
    columns = [
        "source_frame",
        "track_id",
        "class_name",
        "video",
        "center_x",
        "center_y",
    ]
    speed_columns = ["kinematics_valid", "speed_kmh"]
    headers = pd.read_csv(source, nrows=0).columns
    has_l2 = any(key in headers for key in speed_columns)
    if has_l2:
        if not set(speed_columns) <= set(headers):
            raise ValueError("Expected both L2 validity and speed columns")
        columns.extend(speed_columns)
    # A detector may return no observations at either edge of the window.
    current = window[0] if window else None
    rows = []
    speeds = {} if has_l2 else None
    # Retain only the unfinished frame across chunks. Stabilization acts on
    # box centres here, not the ground-contact points used by L2.
    with pd.read_csv(source, usecols=columns, chunksize=8192) as chunks:
        for data in chunks:
            validate_observations(data, ["center_x", "center_y"])
            if not data.video.eq(recording.video).all():
                raise ValueError("Wrong video for road calibration")
            if not data.source_frame.is_monotonic_increasing:
                raise ValueError("Expected frame-ordered track CSV")
            points = data[["source_frame", "center_x", "center_y"]].rename(
                columns={"center_x": "bottom_x", "center_y": "bottom_y"}
            )
            mapped, _ = stabilize_track_points(points, transforms, recording.reference)
            data[["x", "y"]] = (
                mapped[["projection_x", "projection_y"]].to_numpy() / recording.scale
            )
            if has_l2:
                if data.kinematics_valid.dtype != bool:
                    raise ValueError("Expected boolean kinematics_valid")
                valid = data.loc[data.kinematics_valid, "speed_kmh"]
                if not np.isfinite(valid).all() or (valid < 0).any():
                    raise ValueError("Invalid L2 speed")
            for row in data.itertuples(index=False):
                f, i = int(row.source_frame), int(row.track_id)
                if f < 0 or f >= recording.frames or (window and f > window[1]):
                    raise ValueError(f"Frame {f} outside calibrated recording")
                if current is not None and f != current:
                    if f < current or (f - current) % recording.stride:
                        raise ValueError(f"Invalid CSV frame cadence at {f}")
                    yield RegisteredSample(Frame(current, rows), speeds)
                    for tick in range(current + recording.stride, f, recording.stride):
                        yield RegisteredSample(Frame(tick, []), {} if has_l2 else None)
                    rows = []
                    speeds = {} if has_l2 else None
                current = f
                rows.append(Observation(i, row.class_name, row.x, row.y))
                if speeds is not None and row.kinematics_valid:
                    speeds[i] = row.speed_kmh
    if current is not None:
        yield RegisteredSample(Frame(current, rows), speeds)
        if window:
            for tick in range(
                current + recording.stride, window[1] + 1, recording.stride
            ):
                yield RegisteredSample(Frame(tick, []), {} if has_l2 else None)


def _json_frames(source: Path) -> Iterator[Frame]:
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                f, rows = json.loads(line)
                yield Frame(f, [Observation(*row) for row in rows])
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"Invalid registered observations at line {line_number}"
                ) from exc


def registered_samples(
    source: Path, transforms: Path | None = None, config: L4Config | None = None
) -> Iterator[RegisteredSample]:
    recording = (config or L4Config.load()).recording
    if source.suffix.lower() == ".csv":
        frames = _csv_frames(source, transforms, recording)
    else:
        if transforms is not None:
            raise ValueError("JSONL must already be registered")
        frames = map(RegisteredSample, _json_frames(source))
    previous = None
    any_observations = False
    for sample in frames:
        f, obs = sample.frame
        if (
            type(f) is not int
            or not 0 <= f < recording.frames
            or (previous is not None and f != previous + recording.stride)
        ):
            raise ValueError(f"Invalid frame cadence at {f}")
        seen = set()
        for i, kind, x, y in obs:
            if (
                type(i) is not int
                or i in seen
                or not isinstance(kind, str)
                or not kind
                or not all(type(v) in (int, float) and isfinite(v) for v in (x, y))
            ):
                raise ValueError(f"Invalid or duplicate track at {f}")
            seen.add(i)
        any_observations |= bool(obs)
        previous = f
        yield sample
    if not any_observations:
        raise ValueError("Expected nonempty registered observations")


def registered_frames(
    source: Path, transforms: Path | None = None, config: L4Config | None = None
) -> Iterator[Frame]:
    for sample in registered_samples(source, transforms, config):
        yield sample.frame


def registered(
    source: Path, transforms: Path | None = None, config: L4Config | None = None
):
    """Materialized list format used by earlier notebooks."""
    return [
        (f, [list(row) for row in obs])
        for f, obs in registered_frames(source, transforms, config)
    ]
