"""Image-plane movement classification for a configured camera."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..shared.level_config import L3Config

VEHICLE_CLASSES = {"bicycle", "motorcycle", "tricycle", "car", "van", "truck", "bus"}
MOTOR_VEHICLE_CLASSES = {"motorcycle", "tricycle", "car", "van", "truck", "bus"}


@dataclass(frozen=True)
class Movement:
    track_id: int
    class_name: str
    origin: str
    destination: str
    observations: int
    displacement_pixels: float
    median_speed_kmh: float
    completion_frame: int


@dataclass(frozen=True)
class Trajectory:
    """The selected, contiguous piece, indexed by processed frame."""

    frames: np.ndarray
    points: np.ndarray
    times: np.ndarray

    def through(self, frame: int) -> np.ndarray:
        return self.points[: self.frames.searchsorted(frame, side="right")]


@dataclass(frozen=True)
class Crossing:
    event: Movement
    trajectory: Trajectory


def classify_arm(point: np.ndarray, config: L3Config | None = None) -> int:
    config = config or L3Config.load()
    delta = point - config.center
    return int(np.argmax(config.vectors @ (delta / (np.linalg.norm(delta) + 1e-9))))


def endpoint_sectors(
    points: np.ndarray, config: L3Config | None = None
) -> tuple[int, int]:
    config = config or L3Config.load()
    return classify_arm(points[0], config), classify_arm(points[-1], config)


def median_sectors(
    points: np.ndarray, config: L3Config | None = None
) -> tuple[int, int]:
    config = config or L3Config.load()
    return classify_arm(np.median(points[:3], axis=0), config), classify_arm(
        np.median(points[-3:], axis=0), config
    )


MovementMethod = Callable[[np.ndarray, L3Config], tuple[int, int]]
DEFAULT_MOVEMENT = "endpoint"
MOVEMENT_METHODS: dict[str, MovementMethod] = {
    "endpoint": endpoint_sectors,
    "median": median_sectors,
}


def persistent_classes(data: pd.DataFrame, config: L3Config) -> dict[int, str]:
    result = {}
    for track_id, classes in data.groupby("track_id").class_name:
        kind = classes.mode().iloc[0]
        if len(classes) >= (
            config.person_samples if kind == "person" else config.vehicle_samples
        ):
            result[int(track_id)] = str(kind)
    return result


def longest_piece(track: pd.DataFrame, config: L3Config | None = None) -> pd.DataFrame:
    """One OD candidate per ID; never join across an unobserved interval."""
    config = config or L3Config.load()
    track = track.sort_values("processed_frame")
    breaks = track.processed_frame.diff().ne(1)
    if "segment_id" in track:
        breaks |= track.segment_id.ne(track.segment_id.shift())
    if "source_frame" in track:
        breaks |= track.source_frame.diff().ne(config.recording.stride)
    pieces = breaks.cumsum()
    return track[pieces == pieces.value_counts(sort=False).idxmax()]


def crossings(
    data: pd.DataFrame,
    method: str,
    config: L3Config,
    *,
    persistent: dict[int, str] | None = None,
) -> list[Crossing]:
    if persistent is None:
        persistent = persistent_classes(data, config)
    criteria = config.criteria
    classify = MOVEMENT_METHODS[method]
    selected = []
    for track_id, track in data.groupby("track_id"):
        if track_id not in persistent or len(track) < criteria.minimum_observations:
            continue
        track = longest_piece(track, config)
        if len(track) < criteria.minimum_observations:
            continue
        points = track[["bottom_x", "bottom_y"]].to_numpy(float)
        radial = np.linalg.norm(points - config.center, axis=1)
        displacement = float(np.linalg.norm(points[-1] - points[0]))
        origin, destination = classify(points, config)
        if (
            displacement < criteria.minimum_displacement_pixels
            or min(radial[0], radial[-1]) < criteria.minimum_endpoint_radius_pixels
            or radial.min() > criteria.maximum_center_pass_radius_pixels
            or origin == destination
        ):
            continue
        frames = track.processed_frame.to_numpy(int)
        completion = int(frames[-1])
        for index in range(int(np.argmin(radial)), len(track)):
            if (
                radial[index] >= criteria.minimum_endpoint_radius_pixels
                and classify_arm(points[index], config) == destination
            ):
                completion = int(frames[index])
                break
        event = Movement(
            int(track_id),
            str(track.class_name.mode().iloc[0]),
            config.names[origin],
            config.names[destination],
            len(track),
            round(displacement, 1),
            round(float(track.speed_kmh.median()), 2),
            completion,
        )
        times = (
            track.time_seconds.to_numpy(float)
            if "time_seconds" in track
            else np.array([])
        )
        selected.append(Crossing(event, Trajectory(frames, points, times)))
    return sorted(selected, key=lambda c: c.event.completion_frame)


def build_movements(
    data: pd.DataFrame, method: str = DEFAULT_MOVEMENT, config: L3Config | None = None
) -> tuple[list[Movement], dict[int, np.ndarray]]:
    """Legacy event/point API for the original replay scripts."""
    config = config or L3Config.load()
    selected = crossings(data, method, config)
    points = {c.event.track_id: c.trajectory.points for c in selected}
    for key, track in data.groupby("track_id"):
        if key not in points:
            points[int(key)] = longest_piece(track, config)[
                ["bottom_x", "bottom_y"]
            ].to_numpy(float)
    return [c.event for c in selected], points
