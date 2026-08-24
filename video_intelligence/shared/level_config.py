"""Per-run camera, sector and road settings. No calibration is loaded on import."""

import json
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import numpy as np

DEFAULT_PROFILE = Path(__file__).resolve().parents[1] / "baner.json"


@dataclass(frozen=True)
class Recording:
    video: str
    reference: int
    frames: int
    width: int
    height: int
    scale: float
    nominal_fps: int
    seconds_per_nominal_second: float
    stride: int

    def __post_init__(self):
        for key in ("frames", "width", "height", "nominal_fps", "stride"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Expected positive integer {key}")
        if type(self.reference) is not int or not 0 <= self.reference < self.frames:
            raise ValueError("Reference must be within the recording")
        if not all(
            isfinite(x) and x > 0 for x in (self.scale, self.seconds_per_nominal_second)
        ):
            raise ValueError("Invalid registration scale or timebase")

    @property
    def speed_ticks(self) -> int:
        return max(1, round(self.nominal_fps / self.stride))

    @property
    def speed_seconds(self) -> float:
        return (
            self.speed_ticks
            * self.stride
            / self.nominal_fps
            * self.seconds_per_nominal_second
        )

    @classmethod
    def from_dict(cls, data):
        return cls(**{f.name: data[f.name] for f in fields(cls)})


@dataclass(frozen=True)
class MovementCriteria:
    minimum_observations: int
    minimum_displacement_pixels: float
    minimum_endpoint_radius_pixels: float
    maximum_center_pass_radius_pixels: float

    def __post_init__(self):
        if (
            type(self.minimum_observations) is not int
            or self.minimum_observations < 2
            or any(
                not isfinite(v) or v < 0
                for v in (
                    self.minimum_displacement_pixels,
                    self.minimum_endpoint_radius_pixels,
                    self.maximum_center_pass_radius_pixels,
                )
            )
        ):
            raise ValueError("Invalid movement criteria")


@dataclass(frozen=True)
class L3Config:
    recording: Recording
    location: str
    center: np.ndarray
    names: tuple[str, ...]
    vectors: np.ndarray
    criteria: MovementCriteria
    slow_kmh: float
    person_samples: int
    vehicle_samples: int

    @classmethod
    def load(cls, profile: Path = DEFAULT_PROFILE):
        data = json.loads(profile.read_text(encoding="utf-8"))
        center = np.array(data["center"], float)
        vectors = np.array(list(data["arms"].values()), float)
        if (
            center.shape != (2,)
            or len(vectors) < 2
            or vectors.shape != (len(vectors), 2)
        ):
            raise ValueError("Expected a 2D center and at least two sector vectors")
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        if (
            not np.isfinite(center).all()
            or not np.isfinite(lengths).all()
            or (lengths == 0).any()
        ):
            raise ValueError("Invalid center or sector vector")
        vectors /= lengths
        center.setflags(write=False)
        vectors.setflags(write=False)
        criteria = MovementCriteria(**data["movement_criteria"])
        if any(
            type(data[key]) is not int or data[key] < 1
            for key in ("person_samples", "vehicle_samples")
        ) or not 0 <= data["slow_kmh"] < float("inf"):
            raise ValueError("Invalid persistence or speed threshold")
        return cls(
            Recording.from_dict(data),
            data["location"],
            center,
            tuple(data["arms"]),
            vectors,
            criteria,
            data["slow_kmh"],
            data["person_samples"],
            data["vehicle_samples"],
        )


@dataclass(frozen=True)
class QueueConfig:
    keep_speed: float
    entry_speed: float
    arrival_keep: float
    arrival_entry: float
    reverse: float
    lateral_limit: float
    progress: float
    min_spacing: float
    max_spacing: float
    side_gap: float
    arrival_min: float
    arrival_max: float
    arrival_side: float
    advance: float
    net: float
    gap_ticks: int
    min_ticks: int
    window_seconds: float

    def __post_init__(self):
        if any(not isfinite(getattr(self, f.name)) for f in fields(self)):
            raise ValueError("Queue thresholds must be finite")
        if (
            min(self.gap_ticks, self.min_ticks, self.window_seconds) <= 0
            or self.min_spacing >= self.max_spacing
            or self.arrival_min >= self.arrival_max
        ):
            raise ValueError("Invalid queue timing or spacing")


@dataclass(frozen=True)
class Road:
    inbound: str
    outbound: str
    continue_to: str | None = None
    audit_direction: bool = False


@dataclass(frozen=True)
class L4Config:
    recording: Recording
    geometry: Path
    roads: dict[str, Road]
    band_regions: dict[str, str]
    queue: QueueConfig
    queue_gap_m: float
    hold_px: float
    direction_px: float
    direction_cos: float

    @classmethod
    def load(cls, profile: Path = DEFAULT_PROFILE):
        data = json.loads(profile.read_text(encoding="utf-8"))
        roads = {name: Road(**settings) for name, settings in data["roads"].items()}
        if not roads or set(roads) & {"outside", "junction", ""}:
            raise ValueError("Expected named roads distinct from outside and junction")
        if any(
            r.continue_to is not None and r.continue_to not in roads
            for r in roads.values()
        ):
            raise ValueError("Unknown continuation road")
        if (
            not 0 <= data["direction_cos"] <= 1
            or not 0 < data["queue_gap_m"] < float("inf")
            or any(
                not 0 <= data[key] < float("inf") for key in ("hold_px", "direction_px")
            )
        ):
            raise ValueError("Invalid direction or queue threshold")
        return cls(
            Recording.from_dict(data),
            profile.parent / data["geometry"],
            roads,
            data["band_regions"],
            QueueConfig(**data["queue"]),
            data["queue_gap_m"],
            data["hold_px"],
            data["direction_px"],
            data["direction_cos"],
        )
