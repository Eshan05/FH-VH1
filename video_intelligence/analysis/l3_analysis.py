"""Offline L3 analytics. Rendering and dashboard export consume the same results."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..shared.level_config import L3Config
from .movements import (
    DEFAULT_MOVEMENT,
    MOTOR_VEHICLE_CLASSES,
    Crossing,
    Movement,
    classify_arm,
    crossings,
    persistent_classes,
)


@dataclass(frozen=True)
class FrameMetrics:
    source_frame: int
    processed_frame: int
    time_seconds: float
    active: int
    seen: int
    completed: int
    moving: int
    slow: int
    median_speed: float
    modal: dict[str, int]

    def record(self):
        return {
            "active_road_users": self.active,
            "unique_seen": self.seen,
            "completed_movements": self.completed,
            "moving_motor_vehicles": self.moving,
            "stopped_or_slow_motor_vehicles": self.slow,
            "median_moving_speed_kmh": round(self.median_speed, 2),
            **{
                f"active_{name.lower().replace('-', '_')}": count
                for name, count in self.modal.items()
            },
            "processed_frame": self.processed_frame,
            "source_frame": self.source_frame,
            "time_seconds": self.time_seconds,
        }


@dataclass(frozen=True)
class L3Result:
    config: L3Config
    method: str
    stabilized: bool
    crossings: list[Crossing]
    frames: list[FrameMetrics]
    persistent: dict[int, str]
    speeds: list[int]
    occupancy: dict[str, tuple[float, int]]
    display: dict[int, str]

    def ledger(self) -> pd.DataFrame:
        return pd.DataFrame(
            [asdict(c.event) for c in self.crossings],
            columns=list(Movement.__annotations__),
        )

    def metrics(self) -> pd.DataFrame:
        return pd.DataFrame([frame.record() for frame in self.frames])


SPEED_EDGES = (0, 5, 10, 15, 20, 25, 30, 40, 50, np.inf)


def _display_overrides(data):
    if "display_class" not in data:
        return {}
    if data.display_class.isna().any():
        raise ValueError("Expected one display override per track")
    changed = data.display_class.ne(data.class_name)
    labels = data.loc[data.track_id.isin(data.loc[changed, "track_id"])]
    if labels.empty:
        return {}
    grouped = labels.groupby("track_id").display_class
    if grouped.nunique().ne(1).any():
        raise ValueError("Expected one display override per track")
    return grouped.first().to_dict()


def modal_counts(rows: pd.DataFrame) -> dict[str, int]:
    classes = rows["class_name"]
    return {
        "2/3-WHEEL": int(classes.isin({"bicycle", "motorcycle", "tricycle"}).sum()),
        "LIGHT": int(classes.isin({"car", "van"}).sum()),
        "HEAVY": int(classes.isin({"truck", "bus"}).sum()),
        "PERSON": int((classes == "person").sum()),
    }


def active_frames(data: pd.DataFrame, persistent: dict[int, str]):
    # Yield one frame at a time, including ticks with no persistent IDs.
    for frame, rows in data.groupby("source_frame", sort=True):
        first = rows.iloc[0]
        active = rows[rows.track_id.isin(persistent)].sort_values("track_id")
        yield int(frame), int(first.processed_frame), float(first.time_seconds), active


def analyze(
    data: pd.DataFrame, method: str = DEFAULT_MOVEMENT, config: L3Config | None = None
) -> L3Result:
    config = config or L3Config.load()
    if data.empty:
        raise ValueError("No valid kinematic rows to analyze")
    persistent = persistent_classes(data, config)
    paths = crossings(data, method, config, persistent=persistent)
    seen = set()
    completed = 0
    frames = []
    speeds = np.zeros(len(SPEED_EDGES) - 1, dtype=int)
    occupancy = {arm: [] for arm in config.names}
    for source, processed, time, active in active_frames(data, persistent):
        seen.update(active.track_id)
        while (
            completed < len(paths)
            and paths[completed].event.completion_frame <= processed
        ):
            completed += 1
        vehicles = active[active.class_name.isin(MOTOR_VEHICLE_CLASSES)]
        moving = vehicles.speed_kmh > config.slow_kmh
        values = vehicles.loc[moving, "speed_kmh"].to_numpy(float)
        speeds += np.histogram(values, bins=SPEED_EDGES)[0]
        slow = vehicles.loc[~moving, ["bottom_x", "bottom_y"]].to_numpy(float)
        arms = Counter(config.names[classify_arm(point, config)] for point in slow)
        for arm in config.names:
            occupancy[arm].append(arms[arm])
        frames.append(
            FrameMetrics(
                source,
                processed,
                time,
                len(active),
                len(seen),
                completed,
                len(values),
                len(slow),
                float(np.median(values)) if len(values) else 0.0,
                modal_counts(active),
            )
        )
    return L3Result(
        config,
        method,
        "bottom_x_unstabilized" in data,
        paths,
        frames,
        persistent,
        speeds.tolist(),
        {
            arm: (round(float(np.median(counts)), 1), max(counts))
            for arm, counts in occupancy.items()
        },
        _display_overrides(data),
    )


def summary(result: L3Result) -> dict:
    movements = [c.event for c in result.crossings]
    return {
        "method": "persistent-track aggregate intersection pulse",
        "movement_method": result.method,
        "frames": len(result.frames),
        "persistent_tracks_seen": len(result.persistent),
        "qualifying_movements": len(movements),
        "movement_counts": {
            f"{origin} > {destination}": count
            for (origin, destination), count in Counter(
                (movement.origin, movement.destination) for movement in movements
            ).most_common()
        },
        "modal_movement_counts": dict(
            Counter(movement.class_name for movement in movements)
        ),
        "movement_criteria": asdict(result.config.criteria),
        "notes": [
            "OD counts include only qualifying persistent tracks that change road-arm sector",
            f"stopped/slow means telemetry-grounded speed at or below {result.config.slow_kmh} km/h, not a queue claim",
            "heat overlay is rolling image-plane occupancy, not calibrated density per lane-km",
        ],
    }
